"""Build immutable, resumable shards of causal encoder taps for local head training."""

import argparse
import os
import time
from collections import defaultdict

import numpy as np

from .bird_data import PILOT, ROOT, WEIGHTS, manifest, progress, read
from .bird_spec import WIDTH
from .earlybird_corpus import digest, pcm, write
from .earlybird_stream import block_stream
from .tokens import steps

SEED = 37213


def directory(split, view):
    return PILOT / ("features-" + split + "-" + view)


def layout(rows, view):
    groups = defaultdict(list)
    jitter = view == "shift"
    rng = np.random.default_rng(SEED)
    clocks = np.random.default_rng(SEED + 1)
    for r in rows:
        length = steps(r["samples"])
        bucket = next(k for k in [32, 48, 64, 80, 96, 112, 128, 160, 192, 240, 320] if k >= length)
        groups[bucket].append([r["id"], length, int(clocks.choice([40, 60, 80])) if jitter else 20])
    result = []
    for k, group in sorted(groups.items()):
        rng.shuffle(group)
        batch = max(1, 384 // k)
        size = max(batch, 64 // batch * batch)
        for i in range(0, len(group), size):
            result.append({"rows": group[i : i + size], "length": k, "batch": batch})
    rng.shuffle(result)
    return result


def read_source(split, view):
    return {
        "split": split,
        "view": view,
        "manifest": digest(ROOT / (split + ".jsonl")),
        "encoder": digest(WEIGHTS / "encoder.safetensors"),
        "taps": read(PILOT / "encoder.json")["taps"],
        "precision": "fp16",
        "format": "z20-int8-v1",
        "seed": SEED,
    }


def run(split, view="main", rest=0.010, limit=None):
    import mlx.core as mx

    from .bird_encoder import encode, load_weights, quantize

    if split != "train" and view != "main":
        raise ValueError("Offsets can be varied only on training data.")
    mx.set_cache_limit(160 * 2**20)
    weights = load_weights()
    fn = mx.compile(lambda raw: quantize(encode(weights, raw)[0]))
    rows = manifest(split)
    folder = directory(split, view)
    folder.mkdir(parents=True, exist_ok=True)
    source = read_source(split, view)
    if (folder / "inputs.json").exists():
        assert source == read(folder / "inputs.json")
    else:
        write(folder / "inputs.json", source)
    lookup = {r["id"]: r for r in rows}
    plan = layout(rows, view)
    total = sum(steps(r["samples"]) for r in rows)
    batches = sum((len(e["rows"]) + e["batch"] - 1) // e["batch"] for e in plan)
    stage = {"train": 4, "dev": 5, "test": 8}[split]
    t0 = time.monotonic()
    done = clips = initial = count = 0
    for i, item in enumerate(plan):
        path = folder / f"taps-{i:04d}.npy"
        receipt = path.with_suffix(".json")
        b, k = item["batch"], item["length"]
        group = item["rows"]
        valid = sum(r[1] for r in group)
        if receipt.exists():
            saved = read(receipt)
            assert all(saved[key] == value for key, value in item.items())
            assert saved["sha256"] == digest(path)
            initial += valid
            count += (len(group) + b - 1) // b
        else:
            parts = []
            for start in range(0, len(group), b):
                batch = group[start : start + b]
                raw = np.zeros((b, k, 1280), dtype="f")
                for j, (key, n, phase) in enumerate(batch):
                    raw[j] = block_stream(pcm(lookup[key]), k, phase)
                y = np.array(fn(mx.array(raw))).reshape(b, k, WIDTH)
                for j, (_, n, _) in enumerate(batch):
                    parts.append(y[j, :n].copy())
                count += 1
                if rest:
                    time.sleep(rest)
                if limit and count >= limit:
                    print("Short run completed", count, flush=True)
                    return
            combined = np.concatenate(parts)
            assert combined.shape == (valid, WIDTH) and combined.dtype == np.int8
            if np.any(combined == -128) or np.mean(np.abs(combined.astype("f")[::11])) < 1:
                raise RuntimeError("Unexpected tap values")
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.save(f, combined, allow_pickle=False)
            os.replace(temp, path)
            write(receipt, dict(**item, sha256=digest(path)))
        done += valid
        clips += len(group)
        if done > initial:
            elapsed = time.monotonic() - t0
            rate = (done - initial) / elapsed
            progress(
                stage,
                done,
                total,
                t0,
                initial,
                clips=clips,
                batch=count,
                batches=batches,
                shards=i + 1,
                rate=rate,
                shift=int(view == "shift"),
            )
            if i % 8 == 0 or i == len(plan) - 1 or i < 4:
                print(
                    split,
                    view,
                    "shard",
                    i + 1,
                    len(plan),
                    "batch",
                    count,
                    batches,
                    "clips",
                    clips,
                    "ticks/s",
                    round(rate),
                    "s left",
                    round((total - done) / rate),
                    "peak MiB",
                    mx.get_peak_memory() // 2**20,
                    flush=True,
                )
        if mx.get_cache_memory() > 144 * 2**20:
            mx.clear_cache()
    assert done == total and count == batches and clips == len(rows)
    write(
        folder / "complete.json",
        {
            "inputs": source,
            "batches": batches,
            "shards": len(plan),
            "clips": clips,
            "ticks": done,
            "bytes": done * WIDTH,
        },
    )
    print("Complete", split, view, done, clips, round(time.monotonic() - t0, 1), flush=True)
    mx.clear_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["train", "dev", "test"])
    parser.add_argument("--view", choices=["main", "shift"], default="main")
    parser.add_argument("--rest", type=float, default=0.010)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for split in args.splits:
        run(split, args.view, args.rest, args.limit)
