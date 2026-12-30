"""Prepare training or evaluation features offline on this Mac. No learning here."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..earlybird_corpus import pcm
from ..nemotune.prepare import inputs
from ..nemotune.shared import WEIGHTS
from ..tokens import steps
from .front import dequantize, front, quantize
from .paths import (
    MODEL_SHA,
    PREV,
    PREV_TRAIN_SHA,
    ROOT,
    TRAIN_SHA,
    digest,
    publish,
    read,
    write,
)


def preflight(net, rows):
    import mlx.core as mx

    from ..nemotron import mel

    # Same waveform, different future. Each cut is exactly the claimed arrival time.
    rng = np.random.default_rng(37892)
    n = 16
    x = rng.normal(0, 0.1, n * 1280).astype("f")
    waves = [x]
    ends = [1, 2, 3, 4, 5, 14, 23, 39, 60]
    for end in ends:
        new = x.copy()
        index = end * 320
        new[index:] = rng.normal(0, 0.3, len(new) - index)
        waves.append(new)
    full = mx.concatenate([mel(net, w, n) for w in waves])
    result = np.asarray(front(net, full, n))
    for j, end in enumerate(ends, 1):
        np.testing.assert_array_equal(result[j, :end], result[0, :end])
        assert not np.array_equal(result[j, end:], result[0, end:])
    for p in range(4):
        h = full[:, 2 * p :]
        test = net.encoder.pre_encode(h, mx.full((len(waves),), h.shape[1], dtype=mx.int32))[0]
        np.testing.assert_allclose(result[:, p::4], np.asarray(test[:, :n]), rtol=0.002, atol=0.01)
    # No raw examples are saved here.
    assert rows
    print("Verified all phases, future replacements", sum(ends), flush=True)


def make(split, rest, limit, ticks):
    import mlx.core as mx

    from ..nemotron import load, mel

    assert split in ("train", "dev", "test")
    old = PREV / split
    index = read(old / "index.json")
    assert index["split"] == split and index["model"] == MODEL_SHA == digest(WEIGHTS)
    rows = inputs(split)
    lens = np.array([steps(r["samples"]) for r in rows], np.int32)
    assert len(lens) == index["clips"] and int(lens.sum()) == index["ticks"]
    order = np.argsort(lens, kind="stable")
    train = split == "train"
    if train:
        from ..recovery.pack import validate

        assert digest(old / "index.json") == PREV_TRAIN_SHA and index["manifest"] == TRAIN_SHA
        validate(rows)
    folder = ROOT / split
    folder.mkdir(exist_ok=True, parents=True)
    lineage = {
        "split": split,
        "prev": digest(old / "index.json"),
        "front": digest(Path(__file__).with_name("front.py")),
        "source": digest(Path(__file__)),
        "schema": 1,
    }
    if (folder / "index.json").exists():
        assert read(folder / "index.json")["input"] == lineage
        print("Already prepared", split)
        return
    publish(**{split + "_size": len(rows), split + "_active": 1})
    net = load()
    mx.set_cache_limit(256 * 2**20)
    preflight(net, rows)
    start = time.monotonic()
    parts = []
    for j, rec in enumerate(index["parts"][int(train) :]):
        ids = order[j * 256 : (j + 1) * 256]
        ls = lens[ids]
        name = f"prefix-{j:03d}.npz"
        assert rec["file"] == name
        out = folder / name
        meta = out.with_suffix(".json")
        if meta.is_file():
            record = read(meta)
            assert record["input"] == lineage and digest(out) == record["sha256"]
        else:
            source = old / name
            assert digest(source) == rec["sha256"]
            with np.load(source, allow_pickle=False) as archive:
                assert np.array_equal(ls, archive["lengths"])
                extra = {k: archive[k] for k in ("events", "kind")} if train else {}
                original = archive["x"]
            total = int(ls.sum())
            q = np.empty((4 * total, 1024), np.int8)
            s = np.empty((4 * total, 32), np.float16)
            pos = off = 0
            err = 0.0
            drift = 0.0
            while pos < len(ls):
                stop = min(len(ls), pos + max(1, min(12, ticks // int(ls[-1]))))
                n = int(ls[stop - 1])
                buf = mx.concatenate([mel(net, pcm(rows[i]), n) for i in ids[pos:stop]])
                feat = front(net, buf, n)
                y = np.asarray(feat)
                live = np.arange(4 * n)[None, :] < 4 * ls[pos:stop, None]
                v = y[live]
                a, b = quantize(v)
                sl = slice(4 * off, 4 * off + len(v))
                q[sl] = a
                s[sl] = b
                orig = original[off : off + len(v) // 4].astype("f")
                den = max(1.0, float(np.linalg.norm(orig)))
                drift = max(drift, float(np.linalg.norm(v[::4].astype("f") - orig)) / den)
                err = max(
                    err, float(np.linalg.norm(dequantize(a[::4], b[::4]).astype("f") - orig)) / den
                )
                assert drift < 0.003 and err < 0.025, (drift, err)
                pos = stop
                off += len(v) // 4
                if rest:
                    time.sleep(rest)
            assert off == total and np.isfinite(s).all() and (s > 0).all()
            tmp = out.with_suffix(".writing")
            with tmp.open("wb") as f:
                np.savez(f, q=q, s=s, lengths=ls, **extra)
            tmp.replace(out)
            record = {
                "file": name,
                "input": lineage,
                "sha256": digest(out),
                "size": out.stat().st_size,
                "clips": len(ids),
                "frames": len(q),
                "events": len(extra.get("events", ())),
                "relative": err,
                "drift": drift,
            }
            write(meta, record)
        parts.append(record)
        done = min((j + 1) * 256, len(lens))
        publish(**{split + "_prep": done})
        if j % 4 == 0 or done == len(lens):
            print(
                split,
                done,
                len(lens),
                round(time.monotonic() - start, 1),
                "s",
                round(record["relative"], 5),
                flush=True,
            )
        if limit and j + 1 >= limit:
            return
    assert sum(p["clips"] for p in parts) == len(lens) and sum(
        p["frames"] for p in parts
    ) == 4 * int(lens.sum())
    assert sum(p["events"] for p in parts) == index["events"]
    final = {
        "input": lineage,
        "parts": parts,
        "model": MODEL_SHA,
        "manifest": index["manifest"],
        "clips": len(lens),
        "frames": 4 * int(lens.sum()),
        "events": index["events"],
        "source": index["source"],
        "license": index["license"],
        "transform": "Causal numerical features at 20 ms, per-tick int8 with half scales. Training labels only in training split.",
    }
    write(folder / "index.json", final)
    publish(**{split + "_active": 0})
    print(split, "verified", digest(folder / "index.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("--limit", type=int)
    p.add_argument("--rest", type=float, default=0.012)
    p.add_argument("--ticks", type=int, default=362)
    a = p.parse_args()
    make(a.split, a.rest, a.limit, a.ticks)
