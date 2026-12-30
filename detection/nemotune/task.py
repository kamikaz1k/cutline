"""Causal classifier and onset, endpoint and playback-deadline supervision."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..head import Block
from .encoder import TAPS, WIDTH

# 5 age bins, remaining activity, 3 deadline-related early and broad scores,
# confirmation, end time, first phoneme, 500 ms deadline and prefix evidence.
TASK = (
    0.057,
    0.091,
    0.116,
    0.050,
    0.012,
    0.070,
    0.073,
    0.104,
    0.105,
    0.090,
    0.025,
    0.052,
    0.065,
    0.050,
    0.040,
)
CLASSES = (1.0, 4.0, 5.0, 10.0, 14.0, 9.0)
FEATURES = len(TAPS) * WIDTH


def labels(lengths, events):
    lengths = np.asarray(lengths, np.int64)
    off = lengths.cumsum() - lengths
    out = np.zeros((int(lengths.sum()), len(TASK)), np.int8)
    for i, c, a, b, p in np.asarray(events, dtype=np.int64):
        assert 0 <= i < len(lengths) and 1 <= c <= 5 and 0 <= a <= p < b

        def deadline(delay, range_ms, a=a, p=p):
            # Arrival tick + 20 ms safety + 16 ms nominal service, rounded onto the edit grid.
            last = (p // 20) * 20 + delay - 36
            return max(a + 40, last - range_ms), last

        windows = (
            (a + 80, a + 225),
            (a + 160, a + 305),
            (a + 240, a + 465),
            (a + 480, a + 705),
            (a + 720, a + 965),
            (a + 60, b + 10),
            deadline(100, 105),
            deadline(250, 135),
            (a + 80, min(a + 800, b + 440)),
            (a + 120, min(a + 460, b + 240)),
            (max(a + 60, b - 60), b + 220),
            (a + 60, p + 220),
            deadline(500, 192),
            (a + 60, min(a + 260, p + 150)),
            (a + 160, min(a + 640, b + 160)),
        )
        assert len(windows) == len(TASK)
        for h, (start, stop) in enumerate(windows):
            first = max(0, (start - 20 + 79) // 80)
            last = min(lengths[i], (stop - 20) // 80 + 1)
            if first >= last:
                continue
            values = out[off[i] + first : off[i] + last, h]
            values[:] = np.where((values == 0) | (values == c), c, -100)
    return out


class Head(nn.Module):
    def __init__(self, width=224):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))
        self.project = nn.Linear(FEATURES, width)
        self.blocks = nn.Sequential(*(Block(width, d, 0.18) for d in (1, 2, 4)))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, len(TASK) * 6)
        self.dropout = nn.Dropout(0.2)
        with torch.no_grad():
            self.out.bias.view(len(TASK), 6)[:, 1:] = -4.5

    @torch.no_grad()
    def normalize(self, sample):
        var, avg = torch.var_mean(sample.float(), dim=0, correction=0)
        sigma = var.sqrt().view(len(TAPS), -1)
        floor = sigma.median(-1, keepdim=True).values * 0.20
        self.mean.copy_(avg)
        self.scale.copy_(torch.maximum(sigma, floor.clamp_min(0.001)).reciprocal().flatten())

    def forward(self, x):
        x = ((x.float() - self.mean) * self.scale).clamp(-6, 6)
        x = F.gelu(self.project(self.dropout(x)))
        return self.out(self.norm(self.blocks(x))).reshape(*x.shape[:2], len(TASK), 6)


def objective(logits, truth, kind, weight, tasks):
    pred = logits.float().flatten(0, 2)
    loss = F.cross_entropy(pred, truth.flatten(), weight=weight, reduction="none")
    per_tick = (loss.view_as(truth) * tasks).sum(-1)
    valid = truth[..., 0] != -100
    importance = 1 + 0.75 * (kind[:, None] == 1).float()
    return (per_tick * importance).sum() / (valid * importance).sum().clamp_min(1)


def schedule(lengths, max_ticks=4608):
    """Each example once. Bound attention memory with similarly sized clip batches."""
    lens = np.asarray(lengths, dtype=np.int32)
    assert (lens > 0).all() and (np.diff(lens) >= 0).all()
    page = []
    i = 0
    while i < len(lens):
        stop = i
        while stop < len(lens):
            width = ((int(lens[stop]) + 7) // 8) * 8
            if (stop - i + 1) * width > max_ticks:
                break
            stop += 1
        if stop == i:
            raise ValueError("Clip exceeds batch bound")
        width = (int(lens[stop - 1]) + 7) // 8 * 8
        page.append((i, stop, width))
        i = stop
    # Do not give a lone long clip the gradient weight of a whole batch.
    if len(page) > 1:
        a, b, width = page[-2]
        _, last, end_width = page[-1]
        split = max((last + a) // 2, last - max_ticks // end_width)
        if a < split < b:
            page[-2:] = [(a, split, width), (split, last, end_width)]
    return page
