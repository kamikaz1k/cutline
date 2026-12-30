"""Recompute bounded prefix features on the Mac. Labels never reach the encoder."""

import argparse
import time

import numpy as np

from ..bird_data import manifest
from ..bird_features import Features
from ..bird_io import digest, read
from ..earlybird_corpus import verify_order, write
from ..tokens import steps
from .common import OUT, PILOT, PRIMARY, publish
from .spectrum import WIDTH, spectral


def setup():
    import mlx.core as mx

    from ..bird_live import load_detector

    mx.set_cache_limit(96 * 2**20)
    assert read(PRIMARY) == read(PILOT / "serial/detector.json")
    return load_detector(PRIMARY)


def inputs(split):
    if split == "dev":
        return Features("dev", verify=False).rows
    if split == "test":
        rows = manifest("test")
        verify_order(rows)
        return rows
    raise ValueError("Only evaluation inputs")


def metadata(split, rows):
    import hashlib

    ids = "\n".join(r["sha256"] for r in rows).encode()
    return {"split": split, "order": hashlib.sha256(ids).hexdigest(), "config": digest(PRIMARY)}


def verify(split, rows):
    folder = OUT / split
    info = read(folder / "receipt.json")
    assert info["source"] == metadata(split, rows)
    result = {}
    for key, sig in info["files"].items():
        f = folder / (key + ".npy")
        assert digest(f) == sig
        result[key] = np.load(f, mmap_mode="r", allow_pickle=False)
    return result


def development(rest):
    import mlx.core as mx

    from ..bird_adapt import batches, raw_batch
    from ..bird_batch import logits, margins
    from ..bird_encoder import encode, quantize

    data = Features("dev", verify=False)
    folder = OUT / "dev"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "receipt.json").exists():
        verify("dev", data.rows)
        return
    model = setup()

    def extract(x):
        feat = quantize(encode(model.weights, x)[0]).reshape(*x.shape[:2], 1920)
        return feat, margins(logits(model.head, feat.astype(mx.float32)))

    fn = mx.compile(extract)
    plan = batches(data, 384, 243)
    live = PILOT / "run-05"
    assert digest(live / "dev.npy") == read(live / "best.json")["dev"]
    expected = np.load(live / "dev.npy", mmap_mode="r", allow_pickle=False)
    paths = {key: folder / (key + ".npy") for key in ("x", "m", "sound")}
    buffers = {
        k: np.lib.format.open_memmap(paths[k], mode="w+", dtype=dtype, shape=(data.ticks, *shape))
        for k, dtype, shape in (("x", "i1", (1920,)), ("m", "f", (8, 5)), ("sound", "i1", (WIDTH,)))
    }
    elapsed = time.monotonic()
    done = np.zeros(len(data.rows), bool)
    errors = 0.0
    for j, spec in enumerate(plan, 1):
        raw, _, _ = raw_batch(data, spec)
        a, b = fn(mx.array(raw))
        mx.eval(a, b)
        x, m, sound = np.asarray(a), np.asarray(b), spectral(raw)
        for k, i in enumerate(spec[0]):
            assert not done[i]
            done[i] = True
            off, n = data.offsets[i], data.lens[i]
            dst = slice(off, off + n)
            err = float(np.max(abs(expected[dst] - m[k, :n])))
            errors = max(err, errors)
            for key, val in (("x", x), ("m", m), ("sound", sound)):
                buffers[key][dst] = val[k, :n]
        if j % 100 == 0 or j == len(plan) or j == 1:
            print(
                "Dev",
                j,
                len(plan),
                "clips",
                int(done.sum()),
                "error",
                errors,
                round(time.monotonic() - elapsed, 1),
                "s",
                flush=True,
            )
            publish(dev_count=int(done.sum()), dev_size=len(done))
        if rest:
            time.sleep(rest)
    assert done.all() and errors < 1e-4
    for v in buffers.values():
        v.flush()
    info = {
        "files": {k: digest(v) for k, v in paths.items()},
        "source": metadata("dev", data.rows),
        "maxError": errors,
        "peak": int(mx.get_peak_memory()),
        "seconds": time.monotonic() - elapsed,
    }
    write(folder / "receipt.json", info)
    print(info, flush=True)


def clocks(rows):
    sizes = np.asarray([steps(r["samples"]) for r in rows], np.int32)
    return sizes, np.cumsum(sizes) - sizes


def capture_stream(model):
    """Mirror the serial detector. Keep the intermediate taps before thresholding."""
    import mlx.core as mx

    from ..bird_encoder import encode, quantize
    from ..bird_live import head_step

    def update(raw, enc, h, tick=None):
        z, enc = (
            encode(model.weights, raw, enc, tick)
            if tick is not None
            else encode(model.weights, raw, enc, masks=model.masks)
        )
        q = quantize(z)
        out, h = head_step(model.head, q, h, model.depth, model.hop)
        return q.reshape(-1), out, enc, h

    step = mx.compile(lambda raw, enc, h, tick: update(raw, enc, h, tick))
    steady = mx.compile(lambda raw, enc, h: update(raw, enc, h))

    def stream(data):
        enc, h = model.zero_encoder, model.zero_head
        x = np.empty((len(data), 1920), np.int8)
        m = np.empty((len(data), 8, 5), np.float32)
        for j, audio in enumerate(data):
            raw = mx.array(audio).reshape(1, 1, -1)
            if model.reuse and j >= model.steady_after:
                q, y, enc, h = steady(raw, enc, h)
            else:
                q, y, enc, h = step(raw, enc, h, model.ticks[min(j, 160)])
            mx.eval(q, y, enc, h)
            x[j], m[j] = np.asarray(q), np.asarray(y)
        return x, m

    return stream


def test_inputs(rest):
    """Cache only the frozen baseline, independently of recovery weights and labels."""
    from ..bird_live import blocks
    from ..bird_policy import suppress, values
    from ..earlybird_corpus import pcm

    rows = inputs("test")
    source = metadata("test", rows)
    folder = OUT / "test"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "receipt.json").exists():
        verify("test", rows)
        return
    model = setup()
    stream = capture_stream(model)
    configs = read(PRIMARY)["profiles"]
    sizes, offs = clocks(rows)
    ticks = int(sizes.sum())
    keys = {"x": ("i1", (1920,)), "m": ("f", (8, 5)), "sound": ("i1", (WIDTH,))}
    paths = {k: folder / (k + ".npy") for k in keys}
    progress = folder / "resume.json"
    initial = 0
    if progress.exists():
        prev = read(progress)
        assert prev["source"] == source
        initial = prev["clips"]
    dest = {
        k: np.lib.format.open_memmap(
            paths[k], mode="r+" if initial else "w+", dtype=dtype, shape=(ticks, *shape)
        )
        for k, (dtype, shape) in keys.items()
    }
    for key, buf in dest.items():
        assert buf.shape == (ticks, *keys[key][1]) and buf.dtype == np.dtype(keys[key][0])
    start = time.monotonic()
    for i in range(initial, len(rows), 30):
        part = read(PILOT / "serial" / f"live-{i:05d}.json")["rows"]
        batch = rows[i : i + 30]
        for j, (r, archive) in enumerate(zip(batch, part, strict=True), i):
            assert archive["id"] == r["id"]
            n = int(sizes[j])
            raw = blocks(pcm(r), n)
            xx, mm = stream(raw)
            assert np.isfinite(mm).all()
            for t in (100, 250, 500):
                name = f"delay{t}_f20"
                rule = configs[name]["rule"]
                val, label = values(mm, np.array([0]), rule)
                ix = np.flatnonzero(val >= rule["threshold"])
                signals = suppress(ix, label, np.zeros(n, np.int32), np.array([0])).get(0, [])
                if signals != archive["profiles"][name]["signals"]:
                    raise ValueError(f"Serial baseline drift on clip {j}, {name}")
            region = slice(offs[j], offs[j] + n)
            dest["x"][region], dest["m"][region], dest["sound"][region] = xx, mm, spectral(raw)
            if rest:
                time.sleep(rest)
        stop = i + len(batch)
        for buf in dest.values():
            buf.flush()
        write(progress, {"source": source, "clips": stop})
        publish(cached=stop, cache_total=len(rows))
        if i % 300 == 0 or stop == len(rows):
            print(
                stop,
                len(rows),
                round(time.monotonic() - start, 1),
                "s, serial scores and three gates checked",
                flush=True,
            )
    info = {
        "source": source,
        "files": {k: digest(path) for k, path in paths.items()},
        "ticks": ticks,
        "equalEvents": 3 * len(rows),
    }
    write(folder / "receipt.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--rest", type=float, default=0.012)
    args = p.parse_args()
    (development if args.split == "dev" else test_inputs)(args.rest)
