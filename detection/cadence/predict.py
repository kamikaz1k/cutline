"""Masked MLX inference with independent staggered histories and four-way prefix QA."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..nemotune.predict import batches
from ..nemotune.prepare import inputs
from ..tokens import steps
from .artifacts import available, weights
from .front import dequantize
from .paths import MODEL_SHA, PREV, ROOT, digest, publish, read, write


def load(name):
    import mlx.core as mx

    from ..nemotron import load as load_base
    from ..nemotune.shared import WEIGHTS

    assert digest(WEIGHTS) == MODEL_SHA
    folder, _ = weights(name)
    net = load_base()
    for i, layer in enumerate(net.encoder.layers):
        tag = f"layers.{i}."
        with np.load(folder / f"{name}-layer{i + 1:02d}.npz", allow_pickle=False) as f:
            keys = list(f)
            assert len(keys) == 26 and all(k.startswith(tag) for k in keys)
            layer.load_weights(
                [(k[len(tag) :], mx.array(f[k], dtype=mx.float16)) for k in keys], strict=True
            )
        mx.eval(layer.parameters())
    net.eval()
    mx.set_cache_limit(256 * 2**20)
    with np.load(folder / f"{name}-head.npz", allow_pickle=False) as f:
        params = {k: mx.array(f[k]) for k in f}
    assert params["fast.weight"].shape == (192, 1024) and params["out.weight"].shape == (90, 192)
    return net, params


def hidden(net, x):
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_asr.conformer import create_chunked_limited_mask

    b, n, d = x.shape
    assert d == 1024 and n % 4 == 0
    t = n // 4
    enc = net.encoder
    h = x.reshape(b, t, 4, d).transpose(0, 2, 1, 3).reshape(b * 4, t, d)
    h, pos = enc.pos_enc(h)
    mask = create_chunked_limited_mask(t, 56, 0).astype(h.dtype)
    pos = mx.broadcast_to(pos, (4 * b, *pos.shape[1:]))
    for layer in enc.layers[:8]:
        h = layer(h, pos, mask)
    phases = h.reshape(b, 4, t, d)
    fast = phases.transpose(0, 2, 1, 3).reshape(b, n, d)
    h = phases[:, 0]
    taps = []
    for j, layer in enumerate(enc.layers[8:], 9):
        h = layer(h, pos[:b], mask)
        if j % 4 == 0:
            taps.append(h)
    return fast, mx.concatenate(taps, axis=-1)


def margins(params, fast, slow):
    import mlx.core as mx
    from mlx import nn

    def linear(key, x):
        return mx.addmm(params[key + ".bias"], x, params[key + ".weight"].T)

    def norm(key, x):
        return mx.fast.layer_norm(x, params[key + ".weight"], params[key + ".bias"], 1e-5)

    def project(key, x):
        z = (x.astype(mx.float32) - params[key + "_mean"]) * params[key + "_scale"]
        return nn.gelu(linear(key, mx.clip(z, -6, 6)))

    def path(tag, depth, x):
        for j in range(depth):
            key = f"{tag}.{j}."
            y = norm(key + "norm", x)
            d = 1 << j
            hist = mx.pad(y, [(0, 0), (2 * d, 0), (0, 0)])
            h = mx.concatenate([hist[:, : -2 * d], hist[:, d:-d], y], axis=-1)
            x = x + linear(key + "finish", nn.gelu(linear(key + "mix", h)))
        return x

    u = path("acoustic", 2, project("fast", fast))
    v = project("slow", slow)
    b, t, w = u.shape
    z = nn.gelu(linear("join", mx.concatenate([u, mx.repeat(v, 4, axis=1)], -1)))
    z = (z.reshape(b, t // 4, 4, w) + params["phase"]).reshape(b, t, w)
    y = linear("out", norm("norm", path("blocks", 4, z))).reshape(b, t, 15, 6)
    return y[..., 1:] - y[..., :1]


def parity(net, params):
    import mlx.core as mx

    from ..nemotune.predict import hidden as original
    from .online import LiveHead

    with np.load(ROOT / "train/prefix-000.npz", allow_pickle=False) as f:
        x = dequantize(f["q"][:272], f["s"][:272])
    # Concatenated training frames for an artificial long history. No evaluation data.
    horizons = (1, 2, 3, 4, 21, 94, 231, 264)
    z = np.repeat(x[None], len(horizons) + 1, axis=0)
    for j, k in enumerate(horizons, 1):
        z[j, k:] = 0.0
    f, s = hidden(net, mx.array(z))
    head = margins(params, f, s)
    scores = np.asarray(head)
    assert np.isfinite(scores).all()
    for j, k in enumerate(horizons, 1):
        np.testing.assert_array_equal(scores[j, :k], scores[0, :k])
        assert not np.array_equal(scores[j, k:], scores[0, k:])
    ref = np.asarray(original(net, mx.array(x[None, ::4])))[0].astype("f")
    slow = np.asarray(s[0]).astype("f")
    fast = np.asarray(f[0]).astype("f")
    diff = float(np.linalg.norm(slow - ref) / np.linalg.norm(ref))
    assert diff < 0.015, diff
    inc = LiveHead({k: np.asarray(v) for k, v in params.items()})
    steps = np.stack(
        [inc.step(v, slow[j // 4] if j % 4 == 0 else None) for j, v in enumerate(fast)]
    )
    err = float(np.max(np.abs(steps - scores[0])))
    assert err < 0.001, err
    result = {"prefix": sum(horizons), "phase0": diff, "head": err}
    print("Prefix QA", result, flush=True)
    return result


def folder(split, name):
    return ROOT / (split + "-predictions") / name


def source(split, name):
    assert name in available(split)
    path = ROOT / split / "index.json"
    idx = read(path)
    assert idx["input"]["split"] == split and idx["input"]["prev"] == digest(
        PREV / split / "index.json"
    )
    assert idx["events"] == 0 and idx["model"] == MODEL_SHA
    assert idx["input"]["front"] == digest(Path(__file__).with_name("front.py"))
    assert idx["input"]["source"] == digest(Path(__file__).with_name("prepare.py"))
    signature = {
        "index": digest(path),
        "weights": weights(name, False)[1],
        "program": digest(Path(__file__)),
    }
    sizes = np.array([4 * steps(row["samples"]) for row in inputs(split)], np.int32)
    assert len(sizes) == idx["clips"] and sizes.sum() == idx["frames"]
    return idx, sizes, np.argsort(sizes, kind="stable"), signature


def generate(split, name, limit, rest):
    import mlx.core as mx

    idx, sizes, order, stamp = source(split, name)
    dest = folder(split, name)
    dest.mkdir(exist_ok=True, parents=True)
    pin = dest / "inputs.json"
    if pin.exists():
        assert read(pin) == stamp
    else:
        write(pin, stamp)
    marker = dest / "complete.json"
    if marker.exists():
        assert read(marker)["source"] == stamp
        print("Reusing", name, split)
        return
    names = available(split)

    def progress(n):
        publish(
            **{
                split + "_passes": len(names),
                split + "_model": names.index(name) + 1,
                split + "_clips": n,
                split + "_size": len(order),
            }
        )

    progress(0)
    start = time.monotonic()
    net, params = load(name)
    test = parity(net, params)
    done = 0
    files = {}
    for i, part in enumerate(idx["parts"]):
        path = ROOT / split / part["file"]
        assert path.name == f"prefix-{i:03d}.npz" and digest(path) == part["sha256"]
        ids = order[256 * i : 256 * (i + 1)]
        out = dest / f"scores-{i:03d}.npy"
        sig = out.with_suffix(".json")
        if not sig.exists():
            with np.load(path, allow_pickle=False) as f:
                assert set(f.files) == {"q", "s", "lengths"} and np.array_equal(
                    4 * f["lengths"], sizes[ids]
                )
                v = dequantize(f["q"], f["s"])
            chunks = []
            for ptr, valid in batches(sizes[ids], limit):
                fast, slow = hidden(net, mx.array(v[ptr]))
                q = np.asarray(margins(params, fast, slow))[valid]
                assert len(q) == int(valid.sum()) and np.isfinite(q).all()
                chunks.append(q)
                if rest:
                    time.sleep(rest)
            assert sum(map(len, chunks)) == len(v)
            tmp = out.with_suffix(".temp")
            with tmp.open("wb") as fp:
                np.save(fp, np.concatenate(chunks), allow_pickle=False)
            tmp.replace(out)
            write(sig, {"hash": digest(out)})
        files[out.name] = read(sig)["hash"]
        done += len(ids)
        progress(done)
        if i % 3 == 0 or done == len(sizes):
            print(
                name,
                split,
                done,
                len(sizes),
                round(time.monotonic() - start, 1),
                "s",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB",
                flush=True,
            )
    assert done == len(sizes)
    write(
        marker,
        {
            "source": stamp,
            "parity": test,
            "files": files,
            "seconds": time.monotonic() - start,
            "peak": int(mx.get_peak_memory()),
        },
    )


def predictions(split, name):
    idx, sizes, order, stamp = source(split, name)
    dest = folder(split, name)
    doc = read(dest / "complete.json")
    assert doc["source"] == stamp
    result = np.empty((int(sizes.sum()), 15, 5), np.float32)
    seen = np.zeros(len(order), bool)
    off = sizes.cumsum() - sizes
    for j in range(len(idx["parts"])):
        path = dest / f"scores-{j:03d}.npy"
        assert digest(path) == doc["files"][path.name]
        v = np.load(path, allow_pickle=False)
        start = 0
        for i in order[j * 256 : j * 256 + 256]:
            assert not seen[i]
            n = sizes[i]
            result[off[i] : off[i] + n] = v[start : start + n]
            start += n
            seen[i] = True
        assert start == len(v)
    assert seen.all()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("name", choices=["all", "step8", "step12"])
    p.add_argument("--rest", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=3840)
    a = p.parse_args()
    for tag in available(a.split) if a.name == "all" else [a.name]:
        generate(a.split, tag, a.limit, a.rest)
