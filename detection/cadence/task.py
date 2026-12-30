"""20 ms causal two-rate FastConformer and classifier for the Modal worker."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..head import Block
from ..nemotune.encoder import TAPS, WIDTH, positions

SPLIT = 8
HIDDEN = 192
# Same 15 task meanings as the 80 ms experiment. More weight on early evidence.
TASK = (
    0.07,
    0.09,
    0.095,
    0.038,
    0.012,
    0.058,
    0.125,
    0.10,
    0.095,
    0.085,
    0.015,
    0.046,
    0.056,
    0.078,
    0.037,
)


def targets(lengths, events):
    lengths = np.asarray(lengths, dtype=np.int64)
    off = lengths.cumsum() - lengths
    y = np.zeros((int(lengths.sum()), len(TASK)), np.int8)
    for i, c, a, b, p in np.asarray(events, dtype=np.int64):
        assert 0 <= i < len(lengths) and 1 <= c <= 5 and 0 <= a <= p < b

        def deadline(delay, span, a=a, p=p):
            # Model a fast 8 ms update in supervision. The replay accounts
            # for the slower context updates and for any serial backlog.
            t = p // 20 * 20 + delay - 28
            return max(a + 40, t - span), t

        windows = (
            (a + 60, a + 200),
            (a + 140, a + 300),
            (a + 240, a + 465),
            (a + 480, a + 705),
            (a + 720, a + 965),
            (a + 60, b + 10),
            deadline(100, 100),
            deadline(250, 135),
            (a + 60, min(a + 800, b + 440)),
            (a + 100, min(a + 460, b + 240)),
            (max(a + 60, b - 60), b + 220),
            (a + 60, p + 180),
            deadline(500, 192),
            (a + 40, min(a + 240, p + 120)),
            (a + 160, min(a + 640, b + 160)),
        )
        for k, (start, end) in enumerate(windows):
            lo = max(0, (start + 19) // 20 - 1)
            hi = min(lengths[i], end // 20)
            if lo >= hi:
                continue
            s = y[off[i] + lo : off[i] + hi, k]
            s[:] = np.where((s == 0) | (s == c), c, -100)
    return y


def encode(net, x):
    """First 8 blocks see 4 independent staggered prefix streams.
    Blocks 9–24 only process the phase ending at 20, 100, 180, ... ms.
    """
    b, n, d = x.shape
    assert n % 4 == 0 and d == WIDTH
    y = x.reshape(b, n // 4, 4, d).transpose(1, 2).reshape(b * 4, n // 4, d)
    pos, mask = positions(n // 4, x.device)
    for layer in net.layers[:SPLIT]:
        y = layer(y, pos, mask)
    phases = y.reshape(b, 4, n // 4, d)
    fast = phases.transpose(1, 2).reshape(b, n, d)
    slow = phases[:, 0].contiguous()
    output = []
    for i, layer in enumerate(net.layers[SPLIT:], SPLIT + 1):
        slow = layer(slow, pos, mask)
        if i in TAPS:
            output.append(slow)
    return fast, torch.cat(output, -1)


class DetectorHead(nn.Module):
    def __init__(self, width=HIDDEN):
        super().__init__()
        for tag, size in (("fast", WIDTH), ("slow", WIDTH * len(TAPS))):
            self.register_buffer(tag + "_mean", torch.zeros(size))
            self.register_buffer(tag + "_scale", torch.ones(size))
        self.fast = nn.Linear(WIDTH, width)
        self.slow = nn.Linear(WIDTH * len(TAPS), width)
        self.acoustic = nn.Sequential(Block(width, 1, 0.14), Block(width, 2, 0.14))
        self.phase = nn.Parameter(torch.randn(4, width) * 0.025)
        self.join = nn.Linear(width * 2, width)
        self.blocks = nn.Sequential(*(Block(width, d, 0.16) for d in (1, 2, 4, 8)))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, len(TASK) * 6)
        self.dropout = nn.Dropout(0.2)
        with torch.no_grad():
            self.out.bias.view(len(TASK), 6)[:, 1:] = -4.5

    @torch.no_grad()
    def normalize(self, fast, slow):
        for tag, data in (("fast", fast), ("slow", slow)):
            var, avg = torch.var_mean(data.float(), dim=0, correction=0)
            sigma = var.sqrt().view(-1, WIDTH)
            floor = sigma.median(-1, keepdim=True).values * 0.2
            getattr(self, tag + "_mean").copy_(avg)
            getattr(self, tag + "_scale").copy_(
                torch.maximum(sigma, floor.clamp_min(0.001)).reciprocal().flatten()
            )

    def forward(self, fast, slow):
        b, t, _ = fast.shape
        assert slow.shape == (b, t // 4, WIDTH * len(TAPS)) and t % 4 == 0
        x = ((fast.float() - self.fast_mean) * self.fast_scale).clamp(-6, 6)
        y = ((slow.float() - self.slow_mean) * self.slow_scale).clamp(-6, 6)
        u = self.acoustic(F.gelu(self.fast(self.dropout(x))))
        v = F.gelu(self.slow(self.dropout(y)))
        # A small fraction of the examples force reliance on recent audio.
        if self.training:
            v = v * (torch.rand((b, 1, 1), device=y.device) >= 0.07).to(v.dtype)
        mix = torch.cat((u, v.repeat_interleave(4, dim=1)), dim=-1)
        h = F.gelu(self.join(mix))
        h = (h.reshape(b, t // 4, 4, -1) + self.phase.to(h.dtype)).reshape(b, t, -1)
        return self.out(self.norm(self.blocks(h))).reshape(b, t, len(TASK), 6)
