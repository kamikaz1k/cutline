"""Fixed-size, causal verifier ablations. No speech decoder or future context."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..head import Block

# All variants use the same hidden width, residual blocks, loss and training schedule.
# Only the enabled groups change. Keep zeroed columns for matched initialization.
VARIANTS = {
    "scores": ("scores",),
    "spectrum": ("scores", "sound"),
    "taps": ("scores", "x"),
    "all": ("scores", "x", "sound"),
    "direct": ("x",),
}
SIZES = {"scores": 40, "x": 1920, "sound": 112}
EXTRA = 4
HEADS = 8 + EXTRA
TASK = [0.055, 0.105, 0.16, 0.09, 0.025, 0.045, 0.055, 0.115, 0.13, 0.12, 0.035, 0.065]
assert abs(sum(TASK) - 1) < 1e-6


def targets(lengths, events, phases):
    """Auxiliary windows. Boundary annotations appear only on the loss side."""
    starts = np.cumsum(lengths, dtype=np.int64) - lengths
    out = np.zeros((2, int(lengths.sum()), EXTRA), np.int8)
    for i, c, a, b, p in events:
        assert 0 <= i < len(lengths) and 1 <= c <= 5 and 0 <= a <= p < b
        times = np.arange(int(lengths[i])) * 80 + np.array([20, phases[i]])[:, None]
        spans = (
            (a + 80, min(a + 800, b + 440)),
            (a + 120, min(a + 460, b + 240)),
            (max(a + 60, b - 60), b + 220),
            (a + 60, p + 220),
        )
        for k, (left, right) in enumerate(spans):
            region = out[:, starts[i] : starts[i] + lengths[i], k]
            use = (times >= left) & (times <= right)
            region[use] = np.where((region[use] == 0) | (region[use] == c), c, -100)
    return out


class Verifier(nn.Module):
    """15 updates including the current one. All history is reset on a clip boundary."""

    def __init__(self, variant, width=160, drop=0.19):
        super().__init__()
        self.variant = variant
        self.groups = VARIANTS[variant]
        self.register_buffer("mean", torch.zeros(sum(SIZES.values())))
        self.register_buffer("scale", torch.ones(sum(SIZES.values())))
        self.project = nn.Linear(sum(SIZES.values()), width)
        self.blocks = nn.Sequential(*(Block(width, d, drop) for d in [1, 2, 4]))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, HEADS * 6)
        self.dropout = nn.Dropout(drop)
        with torch.no_grad():
            self.out.bias.reshape(HEADS, 6)[:, 1:].fill_(-4.5)
        self.normalize({})

    def normalize(self, stats):
        cursor = 0
        for key, n in SIZES.items():
            mean, scale = stats.get(key, (0.0, 1.0))
            if key == "scores":
                # Recenter the useful range of acoustic margins. Suppress very
                # negative margins that vary most across out-of-fold models.
                mean, scale = -8.0, 0.46
            if key == "sound":
                scale = scale * 1.5
            self.mean[cursor : cursor + n] = torch.as_tensor(mean)
            self.scale[cursor : cursor + n] = torch.as_tensor(scale if key in self.groups else 0.0)
            cursor += n

    def forward(self, scores, x, sound):
        m = scores.float().flatten(-2)
        if self.training and "scores" in self.groups:
            # Per-clip jitter limits memorization of a particular teacher's scale.
            noise = torch.randn((len(m), 1, 2), device=m.device)
            m = m * (1 + noise[:, :, :1] * 0.045) + noise[:, :, 1:] * 0.36
        z = torch.cat((m, x.float(), sound.float()), dim=-1)
        z = torch.clamp((z - self.mean) * self.scale, -6, 6)
        y = F.gelu(self.project(self.dropout(z)))
        return self.out(self.norm(self.blocks(y))).reshape(*z.shape[:2], HEADS, 6)


def verifier_loss(pred, y, weights, heads, kind):
    per = F.cross_entropy(pred.reshape(-1, 6), y.reshape(-1), weight=weights, reduction="none")
    loss = (per.reshape(*y.shape) * heads).sum(-1)
    # Similar-sounding controls get extra weight in every ablation. All training
    # frames remain eligible. No real-time features include kind or reference times.
    weight = 1 + 0.75 * (kind == 1).float()
    return (loss * weight).sum() / ((y[:, :, 0] != -100) * weight).sum().clamp_min(1)
