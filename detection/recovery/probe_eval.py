"""Controlled layer study. Matched 8 ms accounting only, independent from the product replay."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .calibrate import locked as main_lock
from .calibrate import rank
from .common import BUDGETS, OUT, publish
from .decision import adjusted, branches, cutoffs, events
from .grading import Corpus
from .observations import clocks, inputs, verify
from .probe_inputs import ROOT

NAMES = ("early20", "middle", "final", "both", "sound", "cross", "combined")
LOCK = ROOT / "lock.json"


def directory():
    receipt = read(ROOT / "training.json")
    spec = receipt["worker"]["spec"]
    assert spec["recipe"] == receipt["recipe"] and spec["layers"] == digest(
        ROOT / "train/index.json"
    )
    path = ROOT / ("probe-" + receipt["recipe"][:12])
    assert digest(path / "worker.zip") == spec["recipe"]
    return path


def weights(key):
    assert key in NAMES
    src = directory()
    f = src / (key + ".npz")
    assert digest(f) == read(src / "local.json")[f.name]
    return f


def signature():
    return {
        "main": digest(OUT / "lock.json"),
        "norm": digest(ROOT / "normalization.npz"),
        "script": digest(Path(__file__)),
        "models": {n: digest(weights(n)) for n in NAMES},
        "dev": digest(ROOT / "dev.json"),
    }


def locked():
    info = read(LOCK)
    assert digest(LOCK) == (ROOT / "lock.sha256").read_text().strip()
    assert info["source"] == signature()
    main_lock()
    return info


def input_arrays(split):
    src = ROOT / (split + ".npy")
    assert read(src.with_suffix(".json"))["sha"] == digest(src)
    rows = inputs(split)
    data = verify(split, rows)
    data["layers"] = np.load(src, allow_pickle=False, mmap_mode="r")
    lens, off = clocks(rows)
    assert len(data["layers"]) == int(lens.sum())
    return data, lens, off


def input_batch(data, idx, key):
    # Column order matches the numerical training pack. Unused columns have zero gain.
    x = (
        np.pad(data["x"][idx], ((0, 0), (0, 0), (0, 128)))
        if key == "early20"
        else data["layers"][idx]
    )
    return np.concatenate([data["m"][idx].reshape(*idx.shape, 40), x, data["sound"][idx]], axis=-1)


def produce(split, rest):
    import mlx.core as mx

    from ..bird_batch import logits, margins
    from ..bird_live import load_head

    mx.set_cache_limit(96 * 2**20)
    if split == "test":
        locked()
    data, lens, off = input_arrays(split)
    folder = ROOT / split
    folder.mkdir(exist_ok=True)
    src = signature()
    order = np.argsort(lens, kind="stable")
    plan = []
    for i in range(0, len(lens), 48):
        rows = order[i : i + 48]
        t = np.arange(int(lens[rows].max()))
        valid = t[None, :] < lens[rows, None]
        idx = off[rows, None] + np.where(valid, t, 0)
        plan.append((idx, valid))
    for j, key in enumerate(NAMES, 1):
        dest = folder / (key + ".npy")
        receipt = dest.with_suffix(".json")
        if receipt.exists():
            record = read(receipt)
            assert record["source"] == src and digest(dest) == record["sha"]
            continue
        head = load_head(weights(key))
        start = time.monotonic()
        vals = np.lib.format.open_memmap(dest, mode="w+", dtype="f", shape=(int(lens.sum()), 12, 5))
        for idx, valid in plan:
            arr = input_batch(data, idx, key)
            out = margins(logits(head, mx.array(arr)))
            mx.eval(out)
            vals[idx[valid]] = np.asarray(out)[valid]
            if rest:
                time.sleep(rest)
        assert np.isfinite(vals).all()
        vals.flush()
        record = {
            "source": src,
            "sha": digest(dest),
            "seconds": time.monotonic() - start,
            "cache": digest(ROOT / (split + ".json")),
        }
        write(receipt, record)
        publish(**{"probe_" + split + "_scored": j})
        print(split, key, round(record["seconds"], 2), "s", flush=True)
        del vals, head


def scores(split, key):
    p = ROOT / split / (key + ".npy")
    receipt = read(p.with_suffix(".json"))
    assert receipt["sha"] == digest(p) and receipt["source"] == signature()
    assert receipt["cache"] == digest(ROOT / (split + ".json"))
    return np.load(p, mmap_mode="r", allow_pickle=False)


def score_trial(d, ms, base, mat, idx, threshold):
    signals = events(base, mat, idx, d.owners, d.off, threshold)
    # Use the same fixed endpoint for every layer. Avoid passing the baseline's
    # separate active-word information to layer-only probes.
    return d.playback(signals, ms, 240, 8.0, details=False, check=False)["stats"]


def calibrate():
    main_lock()
    if LOCK.exists():
        locked()
        return
    d = Corpus("dev")
    result = {}
    limits = {ms: d.baseline("adaptive", ms)["stats"] for ms in BUDGETS}
    listings = []
    for key in NAMES:
        y = scores("dev", key)
        for ms in BUDGETS:
            base, options = branches(d.m, y, d.off, ms)
            ref = limits[ms]
            group = []
            for shape in ["window", "joint", "broad"]:
                mat = options[shape]
                idx = np.flatnonzero(mat.max(axis=1) >= -1)
                for penalty in (0.0, 1.0, 2.0):
                    z = adjusted(mat[idx], penalty)
                    cut = cutoffs(d, idx, z, ref["ordinary"], ref["confusable"])["matched"]
                    assert cut > 0
                    s = score_trial(d, ms, base[idx], z, idx, cut)
                    assert s["ordinary"] <= 20 and s["confusable"] <= min(ref["confusable"], 9)
                    group.append(
                        {
                            "key": key,
                            "ms": ms,
                            "shape": shape,
                            "penalty": penalty,
                            "threshold": cut,
                            "dev": s,
                        }
                    )
            best = max(group, key=rank)
            result.setdefault(key, {})[str(ms)] = best
            listings.extend(group)
            print(
                key,
                ms,
                best["shape"],
                [best["dev"][k] for k in ["accepted", "open", "ordinary", "confusable"]],
                flush=True,
            )
    write(ROOT / "candidates.json", listings)
    write(
        LOCK,
        {
            "created": time.time(),
            "source": signature(),
            "selected": result,
            "trials": len(listings),
        },
    )
    (ROOT / "lock.sha256").write_text(digest(LOCK) + "\n")
    print("Locked", digest(LOCK), flush=True)


def evaluate():
    rules = locked()["selected"]
    d = Corpus("test")
    outcomes = {}
    paired = {}
    for key in NAMES:
        y = scores("test", key)
        for ms in BUDGETS:
            cfg = rules[key][str(ms)]
            p, options = branches(d.m, y, d.off, ms)
            val = adjusted(options[cfg["shape"]], cfg["penalty"])
            signals = events(p, val, np.arange(len(val)), d.owners, d.off, cfg["threshold"])
            rec = d.playback(signals, ms, 240, 8.0, details=True, check=True)
            result = rec["stats"]
            outcomes.setdefault(key, {})[str(ms)] = result
            paired.setdefault(key, {})[str(ms)] = rec["words"]
            print(
                key,
                ms,
                [result[k] for k in ["accepted", "open", "ordinary", "confusable"]],
                flush=True,
            )
    write(ROOT / "conditions.json", outcomes)
    write(ROOT / "words.json", paired)
    publish(probe_evaluated=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "test", "calibrate", "evaluate"])
    p.add_argument("--rest", type=float, default=0.015)
    args = p.parse_args()
    if args.stage == "calibrate":
        calibrate()
    elif args.stage == "evaluate":
        evaluate()
    else:
        produce(args.stage, args.rest)
