"""Original small acoustic student. The separate student package implements Earlybird."""

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic import BINS, STAGES
from .head import Block, losses

EMBED = 288


class Stage(nn.Module):
    def __init__(self, inputs, width, dilations, drop):
        super().__init__()
        self.proj = nn.Linear(2 * inputs, width)
        self.blocks = nn.Sequential(*(Block(width, d, drop) for d in dilations))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        # Pair nonoverlapping consecutive frames. The output time is the second input time.
        x = x.reshape(x.size(0), x.size(1) // 2, -1)
        return self.norm(self.blocks(F.gelu(self.proj(x))))


class Small(nn.Module):
    def __init__(self, drop=0.12):
        super().__init__()
        self.register_buffer("mean", torch.zeros(BINS))
        self.register_buffer("inv", torch.ones(BINS))
        inputs = BINS
        sequence = []
        for width, dilations in STAGES:
            sequence.append(Stage(inputs, width, dilations, drop))
            inputs = width
        self.stages = nn.Sequential(*sequence)
        self.classifier = nn.Linear(inputs, 18)
        self.drop = nn.Dropout(drop)
        with torch.no_grad():
            self.classifier.bias.view(3, 6)[:, 1:].fill_(-4.5)

    def set_normalization(self, info):
        self.mean.copy_(torch.tensor(info["mean"]))
        self.inv.copy_(torch.tensor(info["std"]).clamp_min(10).reciprocal())

    def forward(self, x, perturb=None):
        b, t = x.shape[:2]
        y = (x.reshape(b, t * 8, BINS).float() - self.mean) * self.inv
        if perturb is not None:
            gain, slope, frequency, mute = perturb
            y = (y + gain + slope) * frequency * mute
        z = self.stages(y)
        return self.classifier(self.drop(z)).reshape(b, t, 3, 6), z


def augment(shape, rng, device):
    """Random gain/tilt, a frequency band and one short gap, sampled once per clip."""
    import numpy as np

    b, t = shape[:2]
    gain = rng.uniform(-0.37, 0.37, (b, 1, 1))
    slope = rng.uniform(-0.25, 0.25, (b, 1, 1)) * np.linspace(-1, 1, BINS)[None, None]
    freq = np.arange(BINS)[None, None] - rng.integers(-6, BINS, size=(b, 1, 1))
    band = (freq < 0) | (freq >= rng.integers(0, 10, size=(b, 1, 1)))
    time = np.arange(t * 8)[None, :, None] - rng.integers(0, t * 8, size=(b, 1, 1))
    mute = (time < 0) | (time >= rng.integers(-3, 7, size=(b, 1, 1)))
    return tuple(
        torch.from_numpy(v.astype(np.float32)).to(device) for v in (gain, slope, band, mute)
    )


def objective(logits, h, labels, weights, horizons, aux, extra, strength):
    main = losses(logits, labels, weights, horizons)
    if extra is None:
        return main
    logits_t, encoded = extra
    valid = labels != -100
    # Include near misses and the teacher's negative evidence. Preserve true labels.
    temperature = 2.0
    target = F.log_softmax(logits_t.float() / temperature, dim=-1)
    pred = F.log_softmax(logits / temperature, dim=-1)
    divergence = (target.exp() * (target - pred)).sum(dim=-1) * temperature**2
    each = divergence * valid.float() * (1 + 3 * (labels > 0).float()) * horizons
    n = valid[..., 0].float().sum().clamp_min(1)
    kl = each.sum() / n
    # Normalize the two regression tasks independently. Early phonetic states
    # and the direct detector's bottleneck use different scales.
    teacher = encoded.float() / 32
    z = aux(h)

    def similarity(a, b):
        return (a * b).sum(dim=-1) * torch.rsqrt((a * a).sum(dim=-1) * (b * b).sum(dim=-1) + 1e-6)

    first = similarity(z[..., :128], teacher[..., :128])
    last = similarity(z[..., 128:], teacher[..., 128:])
    rep = 1 - ((first + last) * 0.5 * valid[..., 0].float()).sum() / n
    return main + strength * (0.65 * kl + 0.18 * rep)


@torch.inference_mode()
def predict(data, net, device, frame_cap=5000):
    import numpy as np

    net.eval()
    out = []
    for x, _, valid, _, _ in data.groups(frame_cap=frame_cap):
        y, _ = net(torch.from_numpy(x).to(device))
        margin = (y[..., 1:] - y[..., :1]).cpu().numpy()
        out.append(margin[valid])
        if device == "mps" and torch.mps.driver_allocated_memory() > 1600 * 2**20:
            torch.mps.empty_cache()
    values = np.concatenate(out)
    if len(values) != sum(data.frames) or not np.isfinite(values).all():
        raise ValueError("Invalid student predictions")
    return values
