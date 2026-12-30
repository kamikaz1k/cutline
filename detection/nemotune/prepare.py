"""Materialize frozen causal subsampler outputs. Only train/ may be staged remotely."""

import argparse
import os
import time

import numpy as np

from ..bird_data import manifest, phones
from ..earlybird_corpus import pcm
from ..tokens import steps
from .shared import BASE, ROOT, WEIGHTS, digest, publish, read, write


def inputs(split):
    if split == "dev":
        from ..bird_features import Features

        return Features(split, verify=False).rows
    return manifest(split)


def encode(net, rows, n):
    import mlx.core as mx

    from ..nemotron import mel

    block = mx.concatenate([mel(net, pcm(r), n) for r in rows])
    y, _ = net.encoder.pre_encode(block, mx.full((len(rows),), n * 8, dtype=mx.int32))
    y = y[:, :n, :].astype(mx.float16)
    mx.eval(y)
    return np.array(y)


def fingerprint(net, rows, dest):
    """Train-only references for checking the CUDA port against MLX before any update."""
    import mlx.core as mx

    from ..nemotron import encode as forward
    from ..nemotron import mel

    sample = [r for r in rows if r["kind"] == "target" and 70 <= steps(r["samples"]) <= 100][:4]
    n = max(steps(r["samples"]) for r in sample)
    x = encode(net, sample, n)
    h = mx.concatenate([mel(net, pcm(r), n) for r in sample])
    taps = []
    forward(net, h, 1, features=taps)
    mx.eval(taps)
    payload = {"x": x, "middle": np.asarray(taps[0]), "final": np.asarray(taps[1])}
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            for k, v in payload.items():
                np.testing.assert_allclose(f[k], v, atol=0.0005)
    else:
        np.savez(dest, **payload)


def main(split, rest):
    import mlx.core as mx

    from ..nemotron import load

    begin = time.monotonic()
    folder = ROOT / split
    folder.mkdir(exist_ok=True, parents=True)
    rows = inputs(split)
    truth = read(ROOT.parent / "sample.json")[split]
    assert len(rows) == truth["clips"] and all(r["split"] == split for r in rows)
    sig = digest(WEIGHTS)
    assert sig == read(ROOT.parent / f"nemotron-80-{split}" / "summary.json")["model_sha256"]
    if split == "train":
        from ..recovery.pack import validate

        validate(rows)
        marks = phones("train", rows)
    lens = np.asarray([steps(r["samples"]) for r in rows], dtype=np.int32)
    order = np.argsort(lens, kind="stable")
    path = folder / "index.json"
    if path.exists():
        old = read(path)
        assert old["model"] == sig and old["manifest"] == truth["sha256"] and old["split"] == split
        assert all(digest(folder / r["file"]) == r["sha256"] for r in old["parts"])
        print(split, "Already verified", len(rows))
        return
    key = "prepare_" + split

    def update(j):
        publish(**{key: int(j), key + "_total": len(rows)})

    update(0)
    net = load()
    mx.set_cache_limit(256 * 2**20)
    parts = []

    def add(p):
        parts.append({"file": p.name, "size": p.stat().st_size, "sha256": digest(p)})

    if split == "train":
        fingerprint(net, rows, folder / "reference.npz")
        add(folder / "reference.npz")
    frames = events = 0
    for start in range(0, len(rows), 256):
        idx = order[start : start + 256]
        part = folder / f"prefix-{start // 256:03d}.npz"
        meta = folder / f"prefix-{start // 256:03d}.json"
        spec = {
            "split": split,
            "offset": start,
            "model": sig,
            "manifest": truth["sha256"],
            "schema": 1,
        }
        if meta.exists():
            header = read(meta)
            assert header["input"] == spec and header["sha"] == digest(part)
            events += header["events"]
        else:
            data = np.empty((int(lens[idx].sum()), 1024), dtype=np.float16)
            pos = 0
            while pos < len(idx):
                n = int(lens[idx[-1]])
                cut = idx[pos : pos + max(2, min(16, 640 // n))]
                y = encode(net, [rows[i] for i in cut], int(lens[cut[-1]]))
                loc = int(lens[idx[:pos]].sum())
                for j, i in enumerate(cut):
                    data[loc : loc + lens[i]] = y[j, : lens[i]]
                    loc += int(lens[i])
                pos += len(cut)
                if rest:
                    time.sleep(rest)
            assert np.isfinite(data).all()
            extra = {}
            ev = []
            if split == "train":
                for j, i in enumerate(idx):
                    r = rows[i]
                    for c, (a, b), p in zip(
                        r["labels"], r["times"], marks.get(r["id"], []), strict=True
                    ):
                        ev.append((j, c, a, b, p or a))
                extra = {
                    "kind": np.array(
                        [("ordinary", "confusable", "target").index(rows[i]["kind"]) for i in idx],
                        np.uint8,
                    ),
                    "events": np.array(ev, np.int32).reshape(-1, 5),
                }
            with part.with_suffix(".wip").open("wb") as f:
                np.savez(f, x=data, lengths=lens[idx], **extra)
            os.replace(part.with_suffix(".wip"), part)
            write(meta, {"input": spec, "sha": digest(part), "events": len(ev)})
            events += len(ev)
        frames += int(lens[idx].sum())
        add(part)
        done = start + len(idx)
        if not start or done % 1024 == 0 or done == len(rows):
            print(
                split,
                done,
                len(rows),
                frames,
                round(time.monotonic() - begin, 1),
                "s",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB",
                flush=True,
            )
            update(done)
    assert frames == int(lens.sum())
    if split == "train":
        assert len(rows) == 30768 and frames == 1890124 and events == 8268
    base = read(BASE / "train/index.json")
    result = {
        "split": split,
        "schema": 1,
        "model": sig,
        "manifest": truth["sha256"],
        "clips": len(rows),
        "ticks": frames,
        "events": events,
        "parts": parts,
        "source": base["source"],
        "license": base["license"],
        "transform": "Causal 80 ms convolutional speech features and numerical supervision only.",
    }
    write(path, result)
    print(split, digest(path), sum(p["size"] for p in parts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("--rest", type=float, default=0.011)
    a = p.parse_args()
    main(a.split, a.rest)
