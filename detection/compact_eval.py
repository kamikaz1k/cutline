"""Score the saved 16-layer model at its fixed development cutoff, then time single streams."""

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from . import nemotron as engine
from .bench import sample, time_stream
from .compact import DEST, SELECTION, WEIGHTS, factory, load_encoder, load_settings
from .compress import weight_bytes
from .corpus import ROOT, audio, digest, write
from .direct import batch_margin
from .gate import Rule, outputs
from .progress import report
from .score import measure, allowance, display
from .staged import frame_scores
from .states import Features, index_batch
from .sweep import pack


def group(net, params, rows, lengths):
    length = int(max(lengths))
    mels = mx.concatenate([engine.mel(net, audio(r), length) for r in rows])
    taps = []
    engine.encode(net, mels, 1, taps)
    q, s = pack(taps, lengths)
    if q.shape != (sum(lengths), 1, 1024):
        raise ValueError("Unexpected number of compact states")
    h = (q.astype(np.float32) * s.astype(np.float32))[:, 0]
    index, valid = index_batch(lengths)
    return batch_margin(params, h[index])[valid]


def sweep(net, settings, split):
    data = Features(split, verify=False)
    params, rule = settings
    folder = ROOT / f"compressed-compact-{split}"
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "inputs.json"
    cfg = dict(
        encoder=digest((DEST / WEIGHTS).with_suffix(".json")),
        selection=digest(DEST / SELECTION),
        source=digest(data.src / "summary.json"),
    )
    if lock.exists() and json.loads(lock.read_text()) != cfg:
        raise ValueError("Different compact experiment in cache")
    write(lock, cfg)
    margins = []
    start = time.monotonic()
    total = sum(data.frames)
    done = fresh = 0
    for i, (_, lengths, off) in enumerate(data.shards):
        path = folder / f"batch-{i:04}.npy"
        mark = path.with_suffix(".json")
        if not mark.is_file():
            pieces = []
            a = 0
            while a < len(lengths):
                n = min(24, max(1, 1152 // int(lengths[min(len(lengths) - 1, a + 23)])))
                batch = lengths[a : a + n]
                rows = data.rows[off + a : off + a + len(batch)]
                pieces.append(group(net, params, rows, batch))
                a += len(batch)
            np.save(path, np.concatenate(pieces), allow_pickle=False)
            write(mark, dict(sha256=digest(path)))
            fresh += int(lengths.sum())
        if json.loads(mark.read_text())["sha256"] != digest(path):
            raise ValueError("Compact margin cache changed")
        margins.append(np.load(path, allow_pickle=False))
        done += int(lengths.sum())
        elapsed = time.monotonic() - start
        if i % 5 == 0 or done == total:
            print(split, off + len(lengths), "/", len(data.rows), round(elapsed, 1), flush=True)
        report(
            phase=13,
            compression_test=int(split == "test"),
            batch=i + 1,
            batches=len(data.shards),
            done=off + len(lengths),
            total=len(data.rows),
            chunk=80,
            elapsed=elapsed,
            eta=elapsed * (total - done) / max(1, fresh),
        )
    pred = np.concatenate(margins)
    if pred.shape != (total, 3, 5) or not np.isfinite(pred).all():
        raise ValueError("Incomplete compact outputs")
    score, cls = frame_scores(pred, data.offsets, rule)
    events = outputs(data, score, cls, Rule(rule.threshold, 2, 0.0, cooldown=rule.cooldown))
    if len(events) != len(data.rows):
        raise ValueError("Missing compact results")
    write(ROOT / f"compact-{split}.json", [dict(id=k, early=v) for k, v in events.items()])
    r = measure(data.rows, events)
    write(ROOT / f"score-compact-{split}.json", r)
    display(r, split, "compact")
    allowance(data.rows, events, split, "compact")


def speed(net, settings):
    source, warm = sample(100)
    create = factory(net, settings)
    result, _ = time_stream(create, source, warm)
    result.update(
        encoder_bytes=weight_bytes(net),
        head_bytes=sum(int(v.nbytes) for v in settings[0].values()),
        peak_mib=mx.get_peak_memory() / 2**20,
    )
    print("Compact", result, flush=True)
    write(ROOT / "live-compact.json", result)
    report(
        compact_rtf=result["rtf"],
        compact_compute=result["compute_ms"]["95"],
        compact_over=result["over_step"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", choices=("dev", "test", "speed"))
    args = p.parse_args()
    net = load_encoder()
    settings = load_settings()
    for task in args.tasks:
        if task == "speed":
            speed(net, settings)
        else:
            sweep(net, settings, task)


if __name__ == "__main__":
    main()
