"""Trainable 80 ms Nemotron 3.5 FastConformer stack. The frozen subsampler runs locally."""

import json
import math
import struct

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WIDTH, HEADS, CONTEXT, DEPTH = 1024, 8, 56, 24
TAPS = (12, 16, 20, 24)


def read_state(path):
    """Only the contiguous BF16 speech blocks of the pinned local MLX conversion."""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        assert 0 < size < 2**22
        header = json.loads(f.read(size))
    z = np.memmap(path, mode="c", dtype=np.uint8)
    after = 8 + size
    out = {}
    for name, rec in header.items():
        if not name.startswith("encoder.layers."):
            continue
        assert rec["dtype"] == "BF16"
        a, b = rec["data_offsets"]
        assert b - a == 2 * math.prod(rec["shape"]) and a >= 0 and b <= len(z) - after
        t = (
            torch.from_numpy(z[after + a : after + b].view(np.uint16))
            .view(torch.bfloat16)
            .reshape(rec["shape"])
        )
        key = name.removeprefix("encoder.")
        if ".depthwise_conv." in key:
            t = t.transpose(1, 2)
        if ".pointwise_conv" in key:
            t = t.squeeze(1)
        out[key] = t
    assert len(out) == 26 * DEPTH
    return out


def to_mlx(name, t):
    if ".depthwise_conv." in name:
        return t.transpose(1, 2)
    if ".pointwise_conv" in name:
        return t.unsqueeze(1)
    return t


def positions(n, device):
    t = torch.arange(n, device=device)
    d = t[:, None] - t[None, :]
    mask = (d < 0) | (d > CONTEXT)
    # Relative position before the standard Transformer-XL shift.
    offsets = torch.arange(n - 1, -n, -1, device=device, dtype=torch.float32)
    freq = (
        torch.arange(0, WIDTH, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / WIDTH)
    ).exp()
    angles = offsets[:, None] * freq[None, :]
    pos = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
    return pos, mask


def shifted(relative):
    b, h, n, width = relative.shape
    assert width == 2 * n - 1
    data = F.pad(relative, (1, 0)).reshape(b, h, 2 * n, n)
    return data[:, :, 1:].reshape(b, h, n, width)[..., :n]


def linear(m, n):
    return nn.Linear(m, n, bias=False)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q = linear(WIDTH, WIDTH)
        self.linear_k = linear(WIDTH, WIDTH)
        self.linear_v = linear(WIDTH, WIDTH)
        self.linear_pos = linear(WIDTH, WIDTH)
        self.linear_out = linear(WIDTH, WIDTH)
        self.pos_bias_u = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))
        self.pos_bias_v = nn.Parameter(torch.zeros(HEADS, WIDTH // HEADS))

    def forward(self, x, pos, mask):
        b, n, d = x.shape

        def view(v):
            return v.reshape(b, n, HEADS, d // HEADS)

        q = view(self.linear_q(x))
        k = view(self.linear_k(x)).transpose(1, 2)
        v = view(self.linear_v(x)).transpose(1, 2)
        p = self.linear_pos(pos).view(-1, HEADS, d // HEADS).permute(1, 2, 0)
        query = (q + self.pos_bias_u.to(q.dtype)).transpose(1, 2)
        qr = (q + self.pos_bias_v.to(q.dtype)).transpose(1, 2)
        rel = shifted(qr @ p)
        logits = (query @ k.transpose(-2, -1) + rel) * ((d // HEADS) ** -0.5)
        a = F.softmax(logits.masked_fill(mask, -torch.inf), -1, dtype=torch.float32).to(v.dtype)
        return self.linear_out((a @ v).transpose(1, 2).reshape(b, n, d))


class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = linear(WIDTH, WIDTH * 4)
        self.linear2 = linear(WIDTH * 4, WIDTH)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class CausalConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.pointwise_conv1 = linear(WIDTH, 2 * WIDTH)
        self.depthwise_conv = nn.Conv1d(WIDTH, WIDTH, 9, groups=WIDTH, bias=False, padding=8)
        self.batch_norm = nn.LayerNorm(WIDTH)
        self.pointwise_conv2 = linear(WIDTH, WIDTH)

    def forward(self, x):
        z = F.glu(self.pointwise_conv1(x), dim=-1)
        z = self.depthwise_conv(z.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)
        return self.pointwise_conv2(F.silu(self.batch_norm(z)))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(WIDTH)
        self.norm_feed_forward2 = nn.LayerNorm(WIDTH)
        self.norm_self_att = nn.LayerNorm(WIDTH)
        self.norm_conv = nn.LayerNorm(WIDTH)
        self.norm_out = nn.LayerNorm(WIDTH)
        self.feed_forward1 = Feed()
        self.feed_forward2 = Feed()
        self.self_attn = Attention()
        self.conv = CausalConv()

    def forward(self, x, pos, mask):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos, mask)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer() for _ in range(DEPTH)])

    def forward(self, x):
        pos, mask = positions(x.size(1), x.device)
        hidden = []
        for i, layer in enumerate(self.layers, 1):
            x = layer(x, pos, mask)
            if i in TAPS:
                hidden.append(x)
        return torch.cat(hidden, -1)


def load_encoder(path, device):
    with torch.device("meta"):
        net = Encoder()
    state = {k: t.to(device=device, dtype=torch.float32) for k, t in read_state(path).items()}
    net.load_state_dict(state, strict=True, assign=True)
    return net


def agreement(x, y):
    xf = x.float().flatten(0, 1)
    yf = y.float().flatten(0, 1)
    cos = F.cosine_similarity(xf, yf)
    return {
        "mean": cos.mean().item(),
        "min": cos.min().item(),
        "relative": ((xf - yf).norm() / yf.norm()).item(),
    }


@torch.no_grad()
def reference(net, ref, device="cuda"):
    x = torch.from_numpy(ref["x"]).float().to(device)
    out = net(x).chunk(len(TAPS), -1)
    return {
        key: agreement(out[j], torch.tensor(ref[key], device=device))
        for key, j in (("middle", 1), ("final", 3))
    }


@torch.no_grad()
def check_local():
    """Compare four training prefixes without placing the full FP32 model in Mac RAM."""
    from .shared import TRAIN, WEIGHTS

    torch.set_num_threads(1)
    refs = np.load(TRAIN / "reference.npz", allow_pickle=False)
    x = torch.from_numpy(refs["x"]).float()
    pos, mask = positions(x.size(1), "cpu")
    weights = read_state(WEIGHTS)
    import time

    print(sum(w.numel() for w in weights.values()), flush=True)
    with torch.device("meta"):
        layer = Layer()
    for i in range(DEPTH):
        prefix = f"layers.{i}."
        layer.load_state_dict(
            {k[len(prefix) :]: v.float() for k, v in weights.items() if k.startswith(prefix)},
            strict=True,
            assign=True,
        )
        x = layer(x, pos, mask)
        if i in (15, 23):
            name = "middle" if i == 15 else "final"
            q = agreement(x, torch.tensor(refs[name]))
            print(name, q, flush=True)
            assert q["mean"] > 0.992 and q["min"] > 0.90
        time.sleep(0.025)


if __name__ == "__main__":
    check_local()
