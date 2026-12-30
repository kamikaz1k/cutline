"""Prefix-exact MLX encoder for the packed Earlybird checkpoint.

Each tick contributes one finalized state per 20 ms and a provisional tail
that is valid ONLY for the current prefix. Subsequent updates inherit just
the finalized states. Batched and single-stream paths use the same math.
"""

import mlx.core as mx
from mlx import nn

from .bird_io import WEIGHTS, digest, read

D = 320
HEADS = 8
AHEAD = (3, 3, 0, 0, 3, 3)
FEATURES = 6 * D


def extend(x, n, previous):
    """Prepend n finalized states for each tick. The following time axis is never read."""
    b, t, k, d = x.shape
    if previous is not None:
        assert t == 1 and previous.shape == (b, 1, n, d)
        return previous
    flat = x.reshape(b, t * k, d)
    indices = mx.arange(t)[:, None] * k + mx.arange(n)[None, :]
    return mx.take(mx.pad(flat, [(0, 0), (n, 0), (0, 0)]), indices, axis=1)


def load_weights(path=WEIGHTS / "encoder.safetensors", fp32=False):
    from .bird_data import PILOT

    if digest(path) != read(PILOT / "encoder.json")["weights"]:
        raise RuntimeError("Unrecognized encoder")
    p = mx.load(str(path))
    dtype = mx.float32 if fp32 else mx.float16
    e = "embedder."
    w = {"k": mx.exp(p[e + "comp.log_k"]), "linear": p[e + "linear.weight"].T.astype(dtype)}
    # The two stride-two convolutions can be evaluated in a single matrix multiply each.
    for layer in ("conv1", "conv2"):
        w[layer] = (
            p[e + layer + ".weight"]
            .transpose(0, 2, 1)
            .reshape(-1, p[e + layer + ".weight"].shape[1] * 5)
            .T.astype(dtype)
        )
        w[layer + "bias"] = p[e + layer + ".bias"].astype(dtype)
    layers = []
    for i in range(6):
        key = f"layers.{i}."
        a = key + "self_attn."
        qkv = mx.concatenate([p[a + s + "_proj.weight"] for s in "qkv"])
        layers.append(
            {
                "qkv": qkv.T.astype(dtype),
                "proj": p[a + "o_proj.weight"].T.astype(dtype),
                "norm": (1 + p[key + "input_layernorm.gamma"]).astype(dtype),
                "post": (1 + p[key + "post_attention_layernorm.gamma"]).astype(dtype),
                "up": p[key + "mlp.fc1.weight"].T.astype(dtype),
                "b1": p[key + "mlp.fc1.bias"].astype(dtype),
                "down": p[key + "mlp.fc2.weight"].T.astype(dtype),
                "b2": p[key + "mlp.fc2.bias"].astype(dtype),
            }
        )
    mx.eval(w, layers)
    return w, layers


def frontend(w, audio, state=None):
    b, t, _ = audio.shape
    stride, remainder = divmod(audio.shape[-1], 320)
    assert remainder == 0 and stride in (1, 2, 4)
    raw = audio.reshape(b, t, stride * 4, 80)
    centered = raw - mx.mean(raw, axis=-1, keepdims=True)
    scaled = centered * mx.rsqrt(mx.mean(centered * centered, axis=-1, keepdims=True) + 1e-6)
    x = nn.silu(mx.arcsinh(scaled * w["k"]).astype(w["linear"].dtype) @ w["linear"])
    saved = []
    for i, (name, count, out) in enumerate(
        (("conv1", 2 * stride, 2 * stride + 2), ("conv2", stride, stride + 3))
    ):
        tail = extend(x[:, :, : 2 * count], 4, None if state is None else state[i])
        z = mx.concatenate([tail, x], axis=2)
        saved.append(z[:, :, 2 * count : 2 * count + 4])
        # Pad activations, not waveforms. Reproduces both stock silence convolutions.
        z = mx.pad(z, [(0, 0), (0, 0), (0, 2 * out + 3 - z.shape[2]), (0, 0)])
        patches = mx.as_strided(
            mx.contiguous(z),
            (b, t, out, 5, z.shape[-1]),
            (
                t * z.shape[2] * z.shape[-1],
                z.shape[2] * z.shape[-1],
                2 * z.shape[-1],
                z.shape[-1],
                1,
            ),
        )
        x = mx.addmm(w[name + "bias"], patches.reshape(b, t, out, -1), w[name])
        if i == 0:
            x = nn.silu(x)
    return x, saved


def attention_mask(k, ahead, ticks, stride, dtype):
    n = 15 + ahead
    qi = mx.arange(15, k + n)[:, None]
    ki = mx.arange(k + n)[None, :]
    valid = ((ki <= qi + ahead) & (ki > qi - 16))[None, :, :]
    if ticks is not None:
        valid = valid & (((ticks + 1) * stride + 3 - k - n)[:, None, None] + ki >= 0)
    return mx.where(valid, 0.0, -1e4).astype(dtype)


def steady_masks(stride):
    """Reuse an identical attention mask once every cached frame is real."""
    k = stride + 3
    out = []
    for ahead in AHEAD:
        out.append(attention_mask(k, ahead, None, stride, mx.float16)[None])
        k += ahead
    mx.eval(out)
    # At tick j, the leftmost input index to the last layer is j*stride-27.
    return (27 + stride - 1) // stride, out


def block(p, x, ahead, ticks, previous=None, stride=4, fixed=None):
    b, t, k, _ = x.shape
    # k = stride stable + 3 padding + cumulative right context.
    n = 15 + ahead
    history = extend(x[:, :, :stride], n, previous)
    seq = mx.concatenate([history, x], axis=2)
    cache = mx.concatenate([history[:, :, stride:], x[:, :, :stride]], axis=2)
    y = mx.fast.layer_norm(seq, p["norm"], None, 1e-5)
    qkv = (y @ p["qkv"]).reshape(b, t, k + n, 3, HEADS, D // HEADS)
    q, key, v = [
        u.squeeze(3).transpose(0, 1, 3, 2, 4).reshape(b * t, HEADS, k + n, -1)
        for u in mx.split(qkv, 3, axis=3)
    ]
    q = q[:, :, 15:]
    if fixed is None:
        bias = attention_mask(k, ahead, ticks, stride, q.dtype)
        # Each clip starts at the same time, so the mask can be shared across clips.
        mask = mx.broadcast_to(bias[None, :, None], (b, t, 1, k + ahead, k + n)).reshape(
            b * t, 1, k + ahead, k + n
        )
    else:
        assert b == t == 1
        mask = fixed
    att = mx.fast.scaled_dot_product_attention(q, key, v, scale=40**-0.5, mask=mask)
    y = seq[:, :, 15:] + att.transpose(0, 2, 1, 3).reshape(b, t, k + ahead, D) @ p["proj"]
    h = mx.fast.layer_norm(y, p["post"], None, 1e-5)
    h = nn.gelu(mx.addmm(p["b1"], h, p["up"]))
    y = y + mx.addmm(p["b2"], h, p["down"])
    if fixed is not None:
        return y, cache
    # Missing states at clip start must remain absent in all later layers.
    pos = (ticks[:, None] + 1) * stride + 3 - (k + ahead) + mx.arange(k + ahead)
    return mx.where((pos >= 0)[None, :, :, None], y, 0), cache


def encode(weights, audio, state=None, ticks=None, until=6, masks=None):
    frontend_w, layers = weights
    if ticks is None:
        ticks = mx.arange(audio.shape[1])
    x, cache = frontend(frontend_w, audio, state)
    selected = []
    for i in range(until):
        x, memory = block(
            layers[i],
            x,
            AHEAD[i],
            ticks,
            None if state is None else state[i + 2],
            stride=audio.shape[-1] // 320,
            fixed=None if masks is None else masks[i],
        )
        if state is not None:
            cache.append(memory)
        if i == 2:
            selected.extend([x[:, :, -5], x[:, :, -2]])
        if i == 5:
            selected.extend([x[:, :, -j] for j in [9, 6, 3, 1]])
    if until != 6:
        return x, mx.stack(selected, axis=2)
    return mx.stack(selected, axis=2), cache


def empty(dtype=mx.float16):
    return [mx.zeros((1, 1, 4, d), dtype=dtype) for d in (D, 2 * D)] + [
        mx.zeros((1, 1, 15 + a, D), dtype=dtype) for a in AHEAD
    ]


def quantize(x):
    # Normalized separately at each tap, per example and time. No cross-time statistics.
    y = mx.fast.layer_norm(x.astype(mx.float32), None, None, 1e-5)
    return mx.clip(mx.round(y * 20), -127, 127).astype(mx.int8)


def check():
    import time

    import numpy as np

    from .bird_data import PILOT, progress

    started = time.monotonic()
    progress(3, 0, 3, started)
    ref = PILOT / "reference.npz"
    assert digest(ref) == read(PILOT / "encoder.json")["reference"]
    with np.load(ref) as z:
        x, y = z["x"], z["y"]
    for j, full in enumerate([True, False]):
        weights = load_weights(fp32=full)
        f = mx.compile(lambda raw, weights=weights: encode(weights, raw)[0])
        out = np.array(f(mx.array(x))).astype("f")
        rel = np.linalg.norm(out - y) / np.linalg.norm(y)
        err = np.abs(out - y)
        print(
            "fp32" if full else "fp16",
            "rel",
            rel,
            "max",
            err.max(),
            "per tap",
            err.mean(axis=(0, 1, 3)),
            out.shape,
            flush=True,
        )
        assert rel < (0.00015 if full else 0.025)
        different = x.copy()
        different[:, 21:] = np.random.default_rng(837).normal(size=different[:, 21:].shape)
        altered = np.array(f(mx.array(different)))
        assert np.array_equal(out[:, :21], altered[:, :21])
        assert not np.array_equal(out[:, 21:], altered[:, 21:])
        progress(3, j + 1, 3, started)
    fn = mx.compile(lambda raw, state, tick: encode(weights, raw, state, tick))
    state = empty()
    ystep = []
    for t in range(x.shape[1]):
        feat, state = fn(mx.array(x[0:1, t : t + 1]), state, mx.array([t]))
        mx.eval(feat, state)
        ystep.append(np.array(feat))
    streaming = np.concatenate(ystep, axis=1).astype("f")
    diff = np.linalg.norm(streaming - out[:1]) / np.linalg.norm(out[:1])
    print("serial rel", diff, "time", time.monotonic() - started)
    assert diff < 0.015 and np.isfinite(streaming).all()
    progress(3, 3, 3, started)
    for b in [4, 8, 12]:
        a = mx.array(np.tile(x[0:1], (b, 1, 1)))
        g = mx.compile(lambda raw: quantize(encode(weights, raw)[0]))
        mx.eval(g(a))
        start = time.monotonic()
        for _ in range(10):
            mx.eval(g(a))
        dt = time.monotonic() - start
        print(
            "batch",
            b,
            "ticks/s",
            round(b * 44 * 10 / dt, 1),
            "peak MiB",
            mx.get_peak_memory() // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    mx.set_cache_limit(150 * 2**20)
    check()
