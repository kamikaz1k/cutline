"""One short, explicitly supplied PCM excerpt. No files, networks or global state."""

import gc
import json
import sys
from time import perf_counter

import numpy as np

from detection.replay import configure, process
from detection.staged_replay import WithStage, load_rule
from .library import RATE, streams


def analyze(raw):
    import mlx.core as mx

    if not RATE // 2 <= len(raw) <= RATE * 2 * 60 or len(raw) % 2:
        raise ValueError("Expected 0.25–60 seconds of 16 kHz mono signed PCM")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    mx.set_cache_limit(384 * 2**20)
    result = {}
    rule = load_rule()
    for variant in ("int4", "student", "teacher"):
        build, modes = configure(variant)
        if variant == "student":
            create = build
        else:

            def create(factory=build):
                return WithStage(factory(), rule)

            modes = (*modes, "staged", "stagedtext")
        # Run the first and steady-state shapes before measuring the clip.
        process(np.zeros(1600, np.float32), create, modes)
        alerts, times, _ = process(x, create, modes)
        result.update(streams(variant, alerts, times))
        del create, build
        gc.collect()
        mx.clear_cache()
    return result


if __name__ == "__main__":
    start = perf_counter()
    pcm = sys.stdin.buffer.read(RATE * 2 * 60 + 1)
    signals = analyze(pcm)
    print(
        json.dumps(
            dict(samples=len(pcm) // 2, signals=signals, elapsed=round(perf_counter() - start, 2)),
            allow_nan=False,
        )
    )
