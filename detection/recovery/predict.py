"""Reproducible serial verifier margins for development or a locked test run."""

import argparse
import time

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .common import OUT, publish
from .native import MASK, SOURCE, Stream
from .observations import clocks, inputs, verify

CANDIDATES = [f"{key}-{epoch:02d}" for epoch in (12, 9, 6) for key in MASK]


def work():
    receipt = read(OUT / "training.json")
    assert receipt["worker"]["index"] == receipt["index"]
    folder = OUT / ("work-" + receipt["recipe"][:12])
    assert digest(folder / "worker.zip") == receipt["recipe"]
    return folder


def weights(name):
    assert name in CANDIDATES
    folder = work()
    f = folder / (name + ".npz")
    assert digest(f) == read(folder / "local.json")[f.name]
    return f


def identity(split, name):
    return {
        "weights": digest(weights(name)),
        "source": digest(OUT / split / "receipt.json"),
        "kernel": digest(SOURCE),
        "wrapper": digest(SOURCE.with_name("native.py")),
    }


def scores(split, name, timed=False):
    path = OUT / split / name
    meta = read(path.with_suffix(".json"))
    assert meta["source"] == identity(split, name)
    key = ".cost.npy" if timed else ".npy"
    f = path.with_suffix(key)
    assert digest(f) == meta[key]
    return np.load(f, allow_pickle=False, mmap_mode="r")


def predict(split, name, data, sizes, offsets, rest):
    path = OUT / split / name
    if path.with_suffix(".json").exists():
        scores(split, name)
        scores(split, name, True)
        return
    src = identity(split, name)
    net = Stream.load(weights(name))
    total = int(sizes.sum())
    p = path.with_suffix(".npy")
    t = path.with_suffix(".cost.npy")
    result = np.lib.format.open_memmap(p, mode="w+", dtype="f", shape=(total, 12, 5))
    costs = np.lib.format.open_memmap(t, mode="w+", dtype="f", shape=(total,))
    start = time.monotonic()
    for i, (n, off) in enumerate(zip(sizes, offsets, strict=True)):
        net.reset()
        region = slice(off, off + n)
        result[region], costs[region] = net.push(
            data["m"][region], data["x"][region], data["sound"][region], timing=True
        )
        if split == "test" and (i + 1) % 500 == 0:
            publish(test_checkpoint_clip=i + 1)
        if rest and i % 10 == 9:
            time.sleep(rest)
    assert np.isfinite(result).all() and (costs > 0).all()
    for item in (result, costs):
        item.flush()
    info = {
        "source": src,
        ".npy": digest(p),
        ".cost.npy": digest(t),
        "params": int(net.p.size),
        "seconds": time.monotonic() - start,
        "median": float(np.median(costs)),
        "p95": float(np.percentile(costs, 95)),
        "p99": float(np.percentile(costs, 99)),
        "mean": float(costs.mean()),
        "ticks": total,
    }
    write(path.with_suffix(".json"), info)
    print(
        split,
        name,
        round(info["seconds"], 2),
        "s, median",
        round(info["median"], 4),
        "ms",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--rest", type=float, default=0.006)
    args = p.parse_args()
    split = args.split
    if split == "test":
        from .calibrate import locked

        names = sorted({s["net"] for s in locked()["settings"] if s["net"]})
        prefix = "test_scored"
    else:
        names = CANDIDATES
        prefix = "dev_scored"
    rows = inputs(split)
    data = verify(split, rows)
    sizes, offsets = clocks(rows)
    assert sum(sizes) == len(data["m"])
    publish(**{prefix: 0, prefix + "_total": len(names)})
    for i, name in enumerate(names):
        predict(split, name, data, sizes, offsets, args.rest)
        publish(**{prefix: i + 1, "test_checkpoint_clip": 0})


if __name__ == "__main__":
    main()
