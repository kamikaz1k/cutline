"""Offline replay of the exact streaming computation. No scoring without a sealed development selection."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..tokens import steps
from .artifacts import check_base, eligible, raw, weights, work
from .prepare import inputs
from .shared import ROOT, TRAIN, digest, publish, read, write

TAPS = (12, 16, 20, 24)


def load(name=None):
    import mlx.core as mx

    from ..nemotron import load as original

    check_base()
    net = original()
    if name:
        assert name.startswith("tuned")
        weights(name)
        src, _ = work()
        for i, layer in enumerate(net.encoder.layers):
            tag = f"layers.{i}."
            with np.load(src / f"{name}-layer{i + 1:02d}.npz", allow_pickle=False) as f:
                keys = list(f)
                assert len(keys) == 26 and all(k.startswith(tag) for k in keys)
                layer.load_weights(
                    [(k[len(tag) :], mx.array(f[k], dtype=mx.float16)) for k in keys], strict=True
                )
            mx.eval(layer.parameters())
        net.eval()
    mx.set_cache_limit(300 * 1024**2)
    return net


def load_head(name):
    import mlx.core as mx

    src, local = work()
    file = src / (name + "-head.npz")
    assert digest(file) == local[file.name]
    with np.load(file, allow_pickle=False) as f:
        z = {k: mx.array(f[k]) for k in f}
    assert z["project.weight"].shape == (224, 4096) and z["out.weight"].shape == (90, 224)
    return z


def hidden(net, x):
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_asr.conformer import create_chunked_limited_mask

    enc = net.encoder
    b, n, _ = x.shape
    h, pos = enc.pos_enc(x)
    pos = mx.broadcast_to(pos, (b, *pos.shape[1:]))
    mask = create_chunked_limited_mask(n, 56, 0).astype(h.dtype)
    taps = []
    for i, layer in enumerate(enc.layers, 1):
        h = layer(h, pos, mask)
        if i in TAPS:
            taps.append(h)
    return mx.concatenate(taps, -1)


def parity(net, head=None):
    """Actual cached step path against masked parallel prefixes. A future perturbation must be invisible."""
    import mlx.core as mx

    from ..bird_batch import logits, margins
    from ..fast import CachedEncoder

    with np.load(TRAIN / "reference.npz", allow_pickle=False) as f:
        x = f["x"][:1]
    first = hidden(net, mx.array(x))
    outputs = np.asarray(first)
    cache = CachedEncoder(net, intermediate_layers=TAPS[:-1])
    state = None
    seq = []
    for j in range(x.shape[1]):
        y, mid, state = cache.step(mx.array(x[:, j : j + 1]), state, j)
        seq.append(mx.concatenate([mid, y], -1))
        mx.eval(state, seq[-1])
    history = mx.concatenate(seq, 1)
    z = np.asarray(history)
    assert z.shape == outputs.shape and np.isfinite(z).all()
    altered = x.copy()
    altered[:, 40:] = 0.0
    other = hidden(net, mx.array(altered))
    np.testing.assert_array_equal(outputs[:, :40], np.asarray(other[:, :40]))
    rms = []
    for i in range(4):
        sl = slice(i * 1024, (i + 1) * 1024)
        u = outputs[:, :, sl].astype("f")
        err = np.linalg.norm(u - z[:, :, sl]) / np.linalg.norm(u)
        rms.append(float(err))
    assert max(rms) < 0.015, rms
    result = {"relative": rms, "frames": len(seq), "unchanged": 40}
    if head is not None:
        a = np.asarray(margins(logits(head, first.astype(mx.float32))))
        b = np.asarray(margins(logits(head, history.astype(mx.float32))))
        d = np.abs(a - b)
        np.testing.assert_array_equal(
            a[:, :40], np.asarray(margins(logits(head, other.astype(mx.float32))))[:, :40]
        )
        result.update(marginMean=float(d.mean()), marginMax=float(d.max()))
        assert d.mean() < 0.05, result
    print("Prefix check", result, flush=True)
    return result


def data(split):
    rows = inputs(split)
    idx = raw(split)
    n = np.array([steps(r["samples"]) for r in rows], np.int32)
    assert len(n) == idx["clips"] and n.sum() == idx["ticks"]
    return idx, n, np.argsort(n, kind="stable")


def parts(split, idx, lens, order):
    for i, part in enumerate(idx["parts"]):
        p = ROOT / split / part["file"]
        assert p.name == f"prefix-{i:03d}.npz" and digest(p) == part["sha256"]
        ids = order[256 * i : 256 * (i + 1)]
        with np.load(p, allow_pickle=False) as f:
            assert set(f.files) == {"x", "lengths"}
            n = f["lengths"]
            assert np.array_equal(n, lens[ids])
            v = f["x"]
        assert len(v) == int(n.sum()) and v.dtype == np.float16
        yield i, ids, n, v


def batches(n, limit):
    offsets = n.cumsum() - n
    k = 0
    while k < len(n):
        count = max(1, limit // int(n[-1]))
        sl = slice(k, min(len(n), k + count))
        tick = np.arange(n[sl].max())[None, :]
        valid = tick < n[sl, None]
        ptr = offsets[sl, None] + np.where(valid, tick, 0)
        yield ptr, valid
        k += count


def path_for(split, base):
    return ROOT / (split + "-predictions") / base


def generate(split, base, rest=0.045, limit=1536):
    import mlx.core as mx

    from ..bird_batch import logits, margins

    cache = base == "stock"
    if cache:
        assert split == "dev"
        names = []
    else:
        names = [
            n for n in eligible(split) if n == base or (base == "frozen" and n.startswith(base))
        ]
        if not names:
            return
    idx, lens, order = data(split)
    folder = path_for(split, base)
    folder.mkdir(exist_ok=True, parents=True)
    source = {
        "model": idx["model"],
        "index": digest(ROOT / split / "index.json"),
        "weights": {name: weights(name) for name in names},
        "prog": digest(Path(__file__)),
    }
    receipt = folder / "complete.json"
    if receipt.exists():
        assert read(receipt)["source"] == source
        print("Reusing", split, base)
        return
    pin = folder / "source.json"
    if pin.exists():
        assert read(pin) == source
    else:
        write(pin, source)
    cached = path_for(split, "stock")
    use_cache = split == "dev" and base == "frozen" and (cached / "complete.json").exists()
    if use_cache:
        manifest = read(cached / "complete.json")
        assert (
            manifest["source"]["index"] == source["index"]
            and manifest["source"]["prog"] == source["prog"]
        )
        net = None
    else:
        net = load(base if base.startswith("tuned") else None)
    heads = {n: load_head(n) for n in names}
    same = parity(net, next(iter(heads.values()), None)) if net is not None else None
    start = time.monotonic()
    total = 0
    files = {}
    print("Scoring", split, base, names, "clips", len(lens), flush=True)
    for j, ids, n, v in parts(split, idx, lens, order):
        dest = folder / f"out-{j:03d}.npz"
        sig = dest.with_suffix(".json")
        if not sig.is_file():
            if use_cache:
                p = cached / dest.name
                assert digest(p) == manifest["files"][p.name]
                with np.load(p, allow_pickle=False) as f:
                    v = f["x"]
            accum = {k: [] for k in (["x"] if cache else names)}
            for ptr, valid in batches(n, limit):
                h = mx.array(v[ptr])
                if not use_cache:
                    h = hidden(net, h)
                result = (
                    {"x": h}
                    if cache
                    else {
                        name: margins(logits(head, h.astype(mx.float32)))
                        for name, head in heads.items()
                    }
                )
                mx.eval(result)
                for name, a in result.items():
                    out = np.asarray(a)[valid]
                    assert np.isfinite(out).all() and len(out) == int(valid.sum())
                    accum[name].append(out)
                if rest:
                    time.sleep(rest)
            with dest.with_suffix(".wip").open("wb") as f:
                np.savez(f, **{k: np.concatenate(v) for k, v in accum.items()})
            dest.with_suffix(".wip").replace(dest)
            write(sig, {"hash": digest(dest)})
        files[dest.name] = read(sig)["hash"]
        total += len(ids)
        if j % 4 == 0 or total == len(lens):
            print(
                base,
                total,
                len(lens),
                round(time.monotonic() - start, 1),
                "s",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB",
                flush=True,
            )
        publish(
            **{
                split + "_clips": total,
                split + "_size": len(lens),
                split + "_model": ("stock", "frozen", "tuned8", "tuned12").index(base),
            }
        )
    assert total == len(lens)
    write(
        receipt,
        {
            "source": source,
            "files": files,
            "parity": same,
            "seconds": time.monotonic() - start,
            "peak": mx.get_peak_memory(),
        },
    )


def predictions(split, name):
    """Undo the stable length ordering, checking all files before grading."""
    assert name in eligible(split)
    base = name if name.startswith("tuned") else "frozen"
    idx, lens, order = data(split)
    folder = path_for(split, base)
    meta = read(folder / "complete.json")
    assert meta["source"]["weights"][name] == weights(name, False)
    assert meta["source"]["index"] == digest(ROOT / split / "index.json") and meta["source"][
        "prog"
    ] == digest(Path(__file__))
    out = np.empty((idx["ticks"], 15, 5), dtype="f")
    off = lens.cumsum() - lens
    done = np.zeros(len(lens), bool)
    for j in range(len(idx["parts"])):
        f = folder / f"out-{j:03d}.npz"
        assert digest(f) == meta["files"][f.name]
        with np.load(f, allow_pickle=False) as buf:
            values = buf[name]
        pos = 0
        for i in order[256 * j : 256 * (j + 1)]:
            assert not done[i]
            n = lens[i]
            out[off[i] : off[i] + n] = values[pos : pos + n]
            done[i] = True
            pos += n
        assert pos == len(values)
    assert done.all() and np.isfinite(out).all()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("mode", choices=("stock", "frozen", "tuned8", "tuned12", "all"))
    p.add_argument("--rest", type=float, default=0.045)
    p.add_argument("--limit", type=int, default=1536)
    args = p.parse_args()
    for model in ["frozen", "tuned8", "tuned12"] if args.mode == "all" else [args.mode]:
        generate(args.split, model, args.rest, args.limit)
