"""Compare identical live arithmetic with fresh vs reusable attention masks on training speech."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .bird_data import PILOT, WEIGHTS, read
from .bird_live import Stream, load_detector
from .earlybird_corpus import digest, write


def audit(reference, hop, raw, rounds):
    """Same input and alternating first method on each repetition."""
    variants = [
        Stream(reference.weights, reference.head, reference.rule, hop, flag)
        for flag in (False, True)
    ]
    assert raw.shape[-1] == 1280
    stream = raw.reshape(-1, hop * 16)
    for item in variants:
        item.warm()
    traces = []
    timings = [[], []]
    half = []
    for j in range(rounds):
        for k in [0, 1] if j % 2 == 0 else [1, 0]:
            item = variants[k]
            item.reset()
            readings = []
            scores = []
            alarms = []
            for i, x in enumerate(stream):
                t = time.perf_counter_ns()
                alert, z = item.push(x, 20 + i * hop)
                readings.append((time.perf_counter_ns() - t) / 1e6)
                if alert:
                    alarms.append(alert)
                scores.append(z.copy())
            y = np.stack(scores)
            if not traces:
                traces.append((y, alarms))
            assert alarms == traces[0][1] and np.isfinite(y).all()
            diff = float(np.abs(y - traces[0][0]).max())
            if diff:
                raise ValueError(f"Changes to output at {hop} ms, maximum difference {diff}")
            timings[k].append(readings)
        half.append([round(float(np.median(values[-1])), 3) for values in timings])
    data = np.asarray(timings)
    point = {"hop": hop, "checks": int(np.prod(data.shape)), "rounds": half, "max_delta": 0}
    for k, name in enumerate(["rebuild", "reuse"]):
        vals = data[k]
        point[name] = {
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "mean": float(vals.mean()),
        }
    point["faster"] = (
        point["reuse"]["median"] < point["rebuild"]["median"]
        and point["reuse"]["mean"] < point["rebuild"]["mean"]
    )
    print(point, flush=True)
    return point


def bench(cfg, rounds):
    mx.set_cache_limit(96 * 2**20)
    info = read(cfg)
    detector = load_detector(cfg)
    ref = PILOT / "reference.npz"
    assert digest(ref) == read(PILOT / "encoder.json")["reference"]
    with np.load(ref) as data:
        audio = data["x"]
    summary = {"config": digest(cfg), "train_pcm": digest(ref), "measurements": []}
    for hop in [80, 40, 20]:
        n = rounds if hop == 80 else 2
        measurement = audit(detector, hop, audio, n)
        summary["measurements"].append(measurement)
        write(PILOT / f"run-{info['run']:02d}" / "speed.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=WEIGHTS / "candidate-01.json")
    p.add_argument("--rounds", type=int, default=6)
    args = p.parse_args()
    bench(args.config, args.rounds)
