"""MLX gradient step for the last two speech layers and the causal temporal classifier."""

import math

import mlx.core as mx

from .bird_batch import logits, normalized
from .bird_encoder import AHEAD, block
from .bird_live import load_head

CLASS_WEIGHTS = [1, 4, 5, 10, 14, 9]
IMPORTANCE = [0.10, 0.18, 0.24, 0.105, 0.055, 0.07, 0.075, 0.175]
MULTIPLIER = 64


def parameters(weights, head_path):
    """FP32 optimizer masters, exactly the same fp16 kernels in forward and live inference."""
    h = load_head(head_path)
    static = {k: h.pop(k) for k in ["mean", "scale"]}
    for i in (4, 5):
        for k, v in weights[1][i].items():
            h[f"tail{i}.{k}"] = v.astype(mx.float32)
    return h, static


def unpack(p, constants):
    h = {k: v for k, v in p.items() if not k.startswith("tail")}
    h.update(constants)
    suffix = [
        {
            k.split(".", 1)[1]: v.astype(mx.float16)
            for k, v in p.items()
            if k.startswith(f"tail{i}.")
        }
        for i in (4, 5)
    ]
    return h, suffix


def suffix_outputs(p, constants, x, low, train=False, drop=0.10):
    head, suffix = unpack(p, constants)
    ticks = mx.arange(x.shape[1])
    for j, layer in enumerate(suffix):
        x, _ = block(layer, x, AHEAD[j + 4], ticks)
    tail = mx.stack([x[:, :, -i] for i in [9, 6, 3, 1]], axis=2)
    taps = mx.concatenate([low, tail], axis=2)
    return logits(head, normalized(taps, train), drop=drop if train else 0)


def objective(log, labels, importance):
    safe = mx.maximum(labels, 0)
    label_scores = mx.take_along_axis(log, safe[..., None], axis=-1).squeeze(-1)
    loss = mx.logsumexp(log, axis=-1) - label_scores
    weight = mx.take(mx.array(CLASS_WEIGHTS, mx.float32), safe, axis=0)
    return mx.sum(mx.where(labels >= 0, loss * weight * importance, 0))


def gradient(constants, drop=0.10):
    def compute(p, x, low, labels):
        z = suffix_outputs(p, constants, x, low, True, drop)
        return objective(z, labels, mx.array(IMPORTANCE)) * (MULTIPLIER / 256)

    return mx.compile(mx.value_and_grad(compute), inputs=mx.random.state, outputs=mx.random.state)


@mx.compile
def accumulate(total, grads):
    return {k: v + grads[k] for k, v in total.items()}


@mx.compile
def step(params, m, v, grads, count, number, base_lr, head_lr):
    """AdamW. Normalize by actual unpadded input count before clipping."""
    grads = {k: g * (256 / MULTIPLIER) / count for k, g in grads.items()}
    norm = mx.sqrt(sum(mx.sum(g * g) for g in grads.values()))
    factor = mx.minimum(1.0, 2.0 / (norm + 1e-12))
    new, first, second = {}, {}, {}
    for k, g in grads.items():
        value = params[k]
        lr = base_lr if k.startswith("tail") else head_lr
        g = g * factor
        a = 0.9 * m[k] + 0.1 * g
        b = 0.98 * v[k] + 0.02 * g * g
        corrected = (a / (1 - 0.9**number)) / (mx.sqrt(b / (1 - 0.98**number)) + 1e-7)
        new[k] = value - lr * (corrected + 0.01 * value)
        first[k] = a
        second[k] = b
    return new, first, second, norm


def schedule(fraction):
    if fraction <= 0.07:
        return 0.1 + 0.9 * fraction / 0.07
    return 0.15 + 0.85 * (0.5 + 0.5 * math.cos(math.pi * (fraction - 0.07) / 0.93))
