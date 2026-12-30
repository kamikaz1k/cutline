"""Portable 80 ms training graph. Read the saved Mac weights without importing MLX.

Input shape is (clips, ticks, 1280). At the first tick, left-pad the observed
20 ms with 60 ms of zeros, just as in bird_live. Never run an unrestricted
full-utterance encoder and trim its output to simulate a streaming model.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bird_head import Detector
from .bird_io import WEIGHTS, digest, read

AHEAD = (3, 3, 0, 0, 3, 3)


def history(core, size):
    """Preceding finalized positions only, shared across the batch."""
    _, ticks, stride, _ = core.shape
    padded = F.pad(core.flatten(1, 2), (0, 0, size, 0))
    return padded.unfold(1, size, stride)[:, :ticks].transpose(-1, -2)


def frontend(w, audio):
    b, t, _ = audio.shape
    x = audio.reshape(b, t, 16, 80).float()
    centered = x - x.mean(dim=-1, keepdim=True)
    scaled = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-6)
    y = F.silu(torch.asinh(scaled * w["k"]) @ w["linear"])
    for name, committed, n in (("conv1", 16, 10), ("conv2", 8, 7)):
        z = torch.cat((history(y[:, :, :committed], 4), y), dim=2)
        z = F.pad(z, (0, 0, 0, 2 * n + 3 - z.shape[2]))
        patches = z.unfold(2, 5, 2).transpose(-1, -2).flatten(-2)
        y = patches @ w[name] + w[name + "bias"]
        if name == "conv1":
            y = F.silu(y)
    return y


def block(p, x, ahead):
    b, t, k, d = x.shape
    n = 15 + ahead
    length = n + k
    z = torch.cat((history(x[:, :, :4], n), x), dim=2)
    normalized = F.layer_norm(z, (d,), p["norm"], eps=1e-5)
    qkv = (normalized @ p["qkv"]).view(b * t, length, 3, 8, 40)
    q, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q = q[:, :, 15:]
    ticks = torch.arange(t, device=x.device)
    col = torch.arange(length, device=x.device)
    row = col[15:, None]
    visible = (col <= row + ahead) & (col > row - 16)
    # History before the beginning of the clip is absent, not observed silence.
    valid = (ticks + 1) * 4 + 3 - length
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


def parameters_for(values, prefix, train):
    return nn.ParameterDict(
        {
            k[len(prefix) :]: nn.Parameter(v, requires_grad=train)
            for k, v in values.items()
            if k.startswith(prefix)
        }
    )


def arrays(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Weight file changed: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files}


class Trainable(nn.Module):
    """Four fixed blocks, two trainable blocks, and the same temporal head."""

    def __init__(self, config=WEIGHTS / "detector.json", dropout=0.20):
        super().__init__()
        config = Path(config)
        cfg = read(config)
        if cfg["hop"] != 80:
            raise ValueError("The training graph expects 80 ms updates")
        enc = arrays(config.parent / cfg["encoder_file"], cfg["encoder_sha256"])
        self.front = parameters_for(enc, "input.", False)
        self.layers = nn.ModuleList(parameters_for(enc, f"{i}.", i >= 4) for i in range(6))
        if len(self.front) != 6 or any(len(x) != 8 for x in self.layers):
            raise ValueError("Expected six Earlybird blocks")
        state = arrays(config.parent / cfg["head"], cfg["sha256"])
        self.head = Detector(width=state["norm.weight"].numel(), depth=2, drop=dropout)
        self.head.load_state_dict(state, strict=True)

    def features(self, audio):
        if audio.ndim != 3 or audio.shape[-1] != 1280 or audio.shape[1] < 1:
            raise ValueError("Expected (batch, steps, 1280) audio")
        x = frontend(self.front, audio)
        taps = []
        for j, layer in enumerate(self.layers):
            x = block(layer, x, AHEAD[j])
            if j == 2:
                taps.extend((x[:, :, -5], x[:, :, -2]))
            if j == 5:
                taps.extend(x[:, :, -i] for i in (9, 6, 3, 1))
        return torch.stack(taps, dim=2)

    def forward(self, audio):
        return self.head(tap_input(self.features(audio)))

    def optimizer_groups(self, encoder_lr=1.8e-5, head_lr=6e-5):
        return [
            {"params": list(self.layers[4:].parameters()), "lr": encoder_lr},
            {"params": list(self.head.parameters()), "lr": head_lr},
        ]

    def export_arrays(self):
        """Return deployable arrays in the Mac format, without changing the locked files."""
        enc = {}
        for prefix, stage in [
            ("input", self.front),
            *[(str(j), p) for j, p in enumerate(self.layers)],
        ]:
            for name, tensor in stage.items():
                dtype = np.float32 if name == "k" else np.float16
                enc[f"{prefix}.{name}"] = tensor.detach().cpu().numpy().astype(dtype)
        head = {
            key: v.detach().float().cpu().numpy().copy()
            for key, v in self.head.state_dict().items()
        }
        return enc, head
