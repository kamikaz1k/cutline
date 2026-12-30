"""Paced causal replay of our existing 4-bit Nemotron staged + text detector."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import wave

import numpy as np
import mlx.core as mx
from detection.replay import configure
from detection.staged_replay import WithStage, load_rule

CLOCK = time.perf_counter_ns


def make_engine():
    construct, _ = configure("int4")
    mx.set_cache_limit(384 * 2**20)
    rule = load_rule()

    def new():
        return WithStage(construct(), rule)

    # Include steady-state caches and all input shapes before starting the clock.
    warm = new()
    for i in range(60):
        warm.step(np.zeros(1280 if i else 320, np.float32))
    return new


def record(raw):
    digest = hashlib.sha256(raw).hexdigest()
    n = len(raw) // 2
    print("PCM", digest, "samples", n, flush=True)
    before = CLOCK()
    model = make_engine()()
    # Same 3 s of charged silence, rounded to the next native detector step.
    last = 320 + max(0, (n + 48000 - 320 + 1279) // 1280) * 1280
    x = np.zeros(last, np.float32)
    x[:n] = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    alerts, feed, compute = [], [], []
    start = CLOCK()
    progress = 15000
    prev = 0
    for end in range(320, last+1, 1280):
        tick = end // 16
        block = x[prev:end]
        prev = end
        deadline = start + tick*1_000_000
        while (remaining := deadline - CLOCK()) > 0:
            time.sleep(remaining / 1e9)
        began = CLOCK()
        decisions = model.step(block)["stagedtext"]
        done = CLOCK()
        feed.append((began-deadline)/1e6)
        compute.append((done-began)/1e6)
        for label, stamp in decisions:
            if stamp != tick:
                raise ValueError("Backdated decision")
            ready = math.ceil((done-start)/1e6)
            alerts.append(dict(label=int(label), heard=tick, ready=ready, final=True))
            print("alert", label, "heard", tick, "ready", ready, flush=True)
        if tick >= progress:
            print("PROGRESS", tick//1000, "of", last//16000, flush=True)
            progress += 15000
    elapsed = math.ceil((CLOCK()-start)/1e6)
    print("Count", len(alerts), "compute", np.percentile(compute, [50, 99]), "lag",
          np.percentile(feed, 99), max(feed), flush=True)
    assets = Path("models/detection")
    fingerprints = {p: hashlib.file_digest((assets/p).open("rb"), "sha256").hexdigest()
                    for p in ("encoder-4.safetensors", "early-head.npz", "early-head.json", "early-staged.json")}
    return dict(alerts=alerts, samples=n, pcmSha256=digest, lastHeard=last//16, elapsedMS=elapsed,
                feedP99MS=float(np.percentile(feed, 99)), feedMaxMS=max(feed),
                computeP50MS=float(np.percentile(compute, 50)), computeP99MS=float(np.percentile(compute, 99)),
                results=len(feed), volatile=0, prepareMS=(start-before)//1_000_000, hashes=fingerprints,
                os=platform.mac_ver()[0], model="Nemotron 3.5 ASR Streaming 0.6B int4 stagedtext")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with wave.open(str(args.audio), "rb") as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
        audio = source.readframes(source.getnframes())
    trace = record(audio)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps(trace, indent=2, allow_nan=False)+"\n")
    partial.replace(args.output)
