"""Temporal classifier on a frozen Earlybird encoder. One score per tick, class and age."""

import torch
from torch import nn
from torch.nn import functional as F

from .bird_spec import NHEADS, WIDTH
from .head import Block


class Detector(nn.Module):
    def __init__(self, width=192, drop=0.17, depth=2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.project = nn.Linear(WIDTH, width)
        self.blocks = nn.Sequential(*[Block(width, d, drop) for d in (1, 2, 4)[:depth]])
        self.dropout = nn.Dropout(drop)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 6 * NHEADS)
        with torch.no_grad():
            self.out.bias.reshape(NHEADS, 6)[:, 1:] = -4.5

    def forward(self, x):
        x = torch.clamp((x.float() - self.mean) * self.scale, -6, 6)
        h = F.gelu(self.project(self.dropout(x)))
        return self.out(self.norm(self.blocks(h))).reshape(*x.shape[:2], NHEADS, 6)

    def normalize(self, mean, scale):
        self.mean.copy_(torch.as_tensor(mean))
        self.scale.copy_(torch.as_tensor(scale))


TASKS = {
    "joint": [0.10, 0.18, 0.24, 0.105, 0.055, 0.07, 0.075, 0.175],
    "later": [0, 0, 0.52, 0.29, 0.19, 0, 0, 0],
    "early": [0.125, 0.23, 0.18, 0.035, 0.015, 0.04, 0.14, 0.235],
}
TASKS["distill"] = TASKS["joint"]


def objective(pred, y, w, heads):
    losses = F.cross_entropy(pred.reshape(-1, 6), y.reshape(-1), weight=w, reduction="none")
    return (losses.reshape(-1, NHEADS) * heads).sum() / (
        y[:, :, 0] != -100
    ).float().sum().clamp_min(1)


@torch.inference_mode()
def inference(net, data, device):
    import numpy as np

    net.eval()
    scores = np.empty((data.ticks, NHEADS, 5), np.float32)
    for i in range(len(data.items)):
        x, _, valid, offset = data.batch(i)
        y = net(torch.from_numpy(x).to(device))
        margin = (y[..., 1:] - y[..., :1]).cpu().numpy()[valid]
        scores[offset : offset + len(margin)] = margin
        if device == "mps" and i % 10 == 0 and torch.mps.driver_allocated_memory() > 900 * 2**20:
            torch.mps.empty_cache()
    assert np.isfinite(scores).all()
    return scores
