"""E02 deployable causal model and the training-only teacher objectives."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..cadence.task import TASK
from ..head import Block

VARIANTS = ("labels", "original", "rapid", "both", "features")
AHEAD = (3, 3, 0, 0, 3, 3)
DILATIONS = (1, 2, 4, 8, 16)
WIDTH = 256
INPUT = 6 * 320

# Same offline graph as bird_torch, advancing one committed position at a time.
def history(core, size):
    """Preceding finalized positions only, shared across the batch."""
    _, ticks, stride, _ = core.shape
    padded = F.pad(core.flatten(1, 2), (0, 0, size, 0))
    return padded.unfold(1, size, stride)[:, :ticks].transpose(-1, -2)


def block(p, x, ahead):
    b, t, k, d = x.shape
    n = 15 + ahead
    length = n + k
    z = torch.cat((history(x[:, :, :1], n), x), dim=2)
    normalized = F.layer_norm(z, (d,), p["norm"], eps=1e-5)
    qkv = (normalized @ p["qkv"]).view(b * t, length, 3, 8, 40)
    q, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q = q[:, :, 15:]
    ticks = torch.arange(t, device=x.device)
    col = torch.arange(length, device=x.device)
    row = col[15:, None]
    visible = (col <= row + ahead) & (col > row - 16)
    # History before the beginning of the clip is absent, not observed silence.
    valid = ticks + 1 + 3 - length
    keep = visible[None] & ((valid[:, None, None] + col) >= 0)
    mask = torch.zeros_like(keep, dtype=q.dtype).masked_fill(~keep, -1e4)
    mask = mask[None, :, None].expand(b, -1, -1, -1, -1).flatten(0, 1)
    attention = F.scaled_dot_product_attention(q, key, value, attn_mask=mask)
    z = z[:, :, 15:] + attention.transpose(1, 2).reshape(b, t, k + ahead, d) @ p["proj"]
    v = F.layer_norm(z, (d,), p["post"], eps=1e-5)
    z = z + F.gelu(v @ p["up"] + p["b1"]) @ p["down"] + p["b2"]
    return z.masked_fill(((valid[:, None] + col[15:]) < 0)[None, :, :, None], 0)


def tap_input(taps):
    # Straight-through quantization preserves the forward pass and the gradient.
    raw = (F.layer_norm(taps.float(), (320,), eps=1e-5) * 20).clamp(-127, 127)
    rounded = raw.round()
    return (raw + (rounded - raw).detach()).flatten(-2)


class Speech(nn.Module):
    def __init__(self, path):
        super().__init__()
        with np.load(path, allow_pickle=False) as file:
            self.layers = nn.ModuleList(
                nn.ParameterDict({k[2:]: nn.Parameter(torch.tensor(file[k], dtype=torch.float32))
                                  for k in file if k.startswith(f"{i}.")})
                for i in range(6)
            )
        assert all(len(p) == 8 for p in self.layers)

    def forward(self, x):
        assert x.ndim == 4 and x.shape[2:] == (4, 320)
        selected = []
        x = x.float()
        for i, p in enumerate(self.layers):
            x = block(p, x, AHEAD[i])
            if i == 2:
                selected.extend([x[:, :, -5], x[:, :, -2]])
            if i == 5:
                selected.extend(x[:, :, -k] for k in (9, 6, 3, 1))
        return tap_input(torch.stack(selected, dim=2))

    def arrays(self):
        return {f"{i}.{k}": v.detach().half().cpu().numpy()
                for i, layer in enumerate(self.layers) for k, v in layer.items()}


class Head(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.register_buffer("mean", torch.zeros(INPUT))
        self.register_buffer("scale", torch.full((INPUT,), 0.05))
        self.project = nn.Linear(INPUT, width)
        self.blocks = nn.Sequential(*(Block(width, d, 0.16) for d in DILATIONS))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, len(TASK) * 6)
        self.drop = nn.Dropout(0.18)
        with torch.no_grad():
            self.out.bias.view(len(TASK), 6)[:, 1:].fill_(-4.5)

    @torch.no_grad()
    def normalize(self, data):
        std, mean = torch.std_mean(data.float(), dim=0)
        self.mean.copy_(mean)
        self.scale.copy_(1.0 / std.clamp_min(1.0))

    def forward(self, x):
        z = ((x.float() - self.mean) * self.scale).clamp(-6, 6)
        y = F.gelu(self.project(self.drop(z)))
        hidden = self.norm(self.blocks(y))
        return self.out(self.drop(hidden)).reshape(*x.shape[:2], len(TASK), 6), hidden

    def arrays(self):
        return {k: v.detach().float().cpu().numpy() for k, v in self.state_dict().items()}


class Hints(nn.Module):
    """This layer is discarded before local inference. Never serves as an input."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.original = nn.Linear(width, 288)
        self.rapid = nn.Linear(width, 128)

    def forward(self, z, mask, original, rapid):
        def penalty(x, y, valid):
            distance = 1.0 - F.cosine_similarity(x.float(), y.float(), dim=-1)
            return (distance * valid).sum() / valid.sum().clamp_min(1)
        return 0.5 * (penalty(self.original(z[:, ::4]), original, mask[:, ::4]) +
                      penalty(self.rapid(z), rapid, mask))


def soft(logits, teacher, target, importance, weights, tasks, temperature=1.6):
    """KL at equal clock times. Scale by the same foreground class and task weights."""
    assert logits.shape[:-1] == target.shape == teacher.shape[:-1]
    assert logits.shape[-1] == 6 and teacher.shape[-1] == 5
    truth = target.clamp_min(0)
    # Margins are differences from the omitted background logit, so prepend zero.
    ref = F.pad(teacher.float(), (1, 0)) / temperature
    output = F.log_softmax(logits.float() / temperature, dim=-1)
    kl = F.kl_div(output, F.log_softmax(ref, dim=-1), reduction="none", log_target=True).sum(-1)
    valid = target != -100
    weight = valid * weights[truth] * tasks
    tick = (kl * weight).sum(-1) * importance
    denom = (valid.any(-1) * importance).sum().clamp_min(1)
    return tick.sum() * temperature**2 / denom


def teach(name, logits, target, kind, weights, tasks, old=None, rapid=None):
    assert name in VARIANTS
    importance = 1.0 + 0.75 * (kind[:, None] == 1).float()
    losses = []
    if name in ("original", "both", "features"):
        # Only the phase aligned at 20, 100, 180, ... ms. Original onset ages
        # 3..5, 6..8 and 9..11 correspond to the student's age tasks 2, 3, 4.
        t = tasks[2:5]
        losses.append(soft(logits[:, ::4, 2:5], old, target[:, ::4, 2:5], importance,
                           weights, t/t.sum()))
    if name in ("rapid", "both", "features"):
        losses.append(soft(logits, rapid, target, importance, weights, tasks))
    return sum(losses) / max(1, len(losses))
