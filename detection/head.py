"""Detect word onsets from causal speech features without invoking the text decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, dilation, drop):
        super().__init__()
        self.d = dilation
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(3 * width, width)
        self.finish = nn.Linear(width, width)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        y = self.norm(x)
        history = F.pad(y, (0, 0, 2 * self.d, 0))
        z = torch.cat((history[:, : -2 * self.d], history[:, self.d : -self.d], y), dim=-1)
        return x + self.drop(self.finish(self.drop(F.gelu(self.mix(z)))))


class Head(nn.Module):
    def __init__(self, width=160, drop=0.16, inputs=2048):
        super().__init__()
        if inputs not in (1024, 2048):
            raise ValueError("Expected one or two speech layers")
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.dropout = nn.Dropout(drop)
        self.project = nn.Linear(inputs, width)
        self.blocks = nn.Sequential(Block(width, 1, drop), Block(width, 2, drop))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 18)
        with torch.no_grad():
            self.out.bias.reshape(3, 6)[:, 1:].fill_(-4.5)

    def normalize(self, mean, scale):
        self.mean.copy_(torch.as_tensor(mean))
        self.scale.copy_(torch.as_tensor(scale))

    def forward(self, x):
        x = torch.clamp((x - self.mean) * self.scale, -6.0, 6.0)
        z = F.gelu(self.project(self.dropout(x)))
        y = self.out(self.norm(self.blocks(z)))
        return y.reshape(*x.shape[:2], 3, 6)


def losses(pred, y, weights, horizons):
    z = F.cross_entropy(pred.reshape(-1, 6), y.reshape(-1), weight=weights, reduction="none")
    z = (z.view(-1, 3) * horizons).sum()
    return z / (y[:, :, 0] != -100).float().sum().clamp_min(1)


def unpack(q, s, device, inputs=2048):
    count = inputs // 1024
    state = torch.from_numpy(q[..., :count, :]).to(device=device)
    scale = torch.from_numpy(s[..., :count, :]).to(device=device)
    return (state.float() * scale.float()).flatten(-2)


@torch.inference_mode()
def inference(features, net, device):
    import numpy as np

    net.eval()
    data = []
    for q, s, _, valid, _ in features.batches():
        y = net(unpack(q, s, device, net.mean.numel()))
        margin = (y[:, :, :, 1:] - y[:, :, :, :1]).cpu().numpy()
        data.append(margin[valid])
        if device == "mps" and torch.mps.driver_allocated_memory() > 1650 * 2**20:
            torch.mps.empty_cache()
    preds = np.concatenate(data)
    if len(preds) != sum(features.frames) or not np.isfinite(preds).all():
        raise ValueError("Invalid frame output")
    return preds
