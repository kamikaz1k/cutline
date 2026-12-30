"""Batched causal head for rapid development sweeps and encoder adaptation on Apple silicon."""

import mlx.core as mx
from mlx import nn

from .bird_encoder import FEATURES, encode, quantize


def normalized(taps, train=False):
    if train:
        # Straight-through estimate of the exact inference quantizer.
        x = mx.fast.layer_norm(taps.astype(mx.float32), None, None, 1e-5) * 20
        x = mx.clip(x, -127, 127)
        x = x + mx.stop_gradient(mx.round(x) - x)
    else:
        x = quantize(taps).astype(mx.float32)
    return x.reshape(*taps.shape[:2], FEATURES)


def logits(head, x, hop=80, drop=0):
    """Use the same 80 and 160 ms delays in all head variants."""

    def linear(name, z):
        return mx.addmm(head[name + ".bias"], z, head[name + ".weight"].T)

    def norm(name, z):
        return mx.fast.layer_norm(z, head[name + ".weight"], head[name + ".bias"], 1e-5)

    def dropout(y):
        if not drop:
            return y
        return y * mx.random.bernoulli(1 - drop, y.shape).astype(y.dtype) / (1 - drop)

    z = mx.clip((x - head["mean"]) * head["scale"], -6, 6)
    y = nn.gelu(linear("project", dropout(z)))
    for j in range(sum(k.endswith(".mix.weight") for k in head)):
        key = f"blocks.{j}."
        u = norm(key + "norm", y)
        d = (2**j) * (80 // hop)
        h = mx.pad(u, [(0, 0), (2 * d, 0), (0, 0)])
        mixed = mx.concatenate([h[:, : -2 * d], h[:, d:-d], u], axis=-1)
        y = y + dropout(linear(key + "finish", dropout(nn.gelu(linear(key + "mix", mixed)))))
    return linear("out", norm("norm", y)).reshape(*x.shape[:2], -1, 6)


def margins(values):
    return values[..., 1:] - values[..., :1]


def batched(weights, head, raw):
    hop = raw.shape[-1] // 16
    return margins(logits(head, normalized(encode(weights, raw)[0]), hop))
