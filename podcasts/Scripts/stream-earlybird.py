"""Paced, one-channel stock Earlybird replay. This program receives no annotations."""

import argparse
import hashlib
import json
import math
import platform
import time
import wave
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from detection.earlybird_stream import (
    HOP,
    REVISION,
    STEP,
    WARM,
    Alerts,
    Windows,
    block_stream,
    load,
)

CLOCK = time.perf_counter_ns


def record(raw, dest, phase=20, guesses=0, paced=True, monitor=False):
    if dest.exists() or dest.with_suffix(".ticks.jsonl").exists():
        raise FileExistsError("Choose a fresh trace name to keep earlier measurements")
    dest.parent.mkdir(parents=True, exist_ok=True)
    begin = CLOCK()
    model, hashes = load()
    import torch

    digest = hashlib.sha256(raw).hexdigest()
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    steps = 1 + math.ceil((len(x) + 48000 - phase * 16) / STEP)
    blocks = block_stream(x, steps, phase)
    print(
        "PCM",
        digest,
        "samples",
        len(x),
        "ticks",
        steps,
        "phase",
        phase,
        "guesses",
        guesses,
        "paced",
        paced,
        flush=True,
    )
    sessions, gate = Windows(model, guesses), Alerts()
    alerts, feed, compute, cpu = [], [], [], []
    tickfile = dest.with_suffix(".ticks.jsonl")
    with torch.inference_mode(), tickfile.open("x") as out:
        # Prime kernels without giving the scored decoder any speech.
        warm = Windows(model, guesses)
        for _ in range(HOP + WARM + 1):
            warm.push(np.zeros(STEP, np.float32))
        del warm
        started = datetime.now(UTC).isoformat()
        start = CLOCK()
        last_ns = 0
        next_log = 15000
        for i, block in enumerate(blocks):
            tick = phase + i * 80
            deadline = tick * 1_000_000
            if paced:
                while (remaining := start + deadline - CLOCK()) > 0:
                    time.sleep(remaining / 1e9)
            cpu_start = time.thread_time_ns()
            began = CLOCK()
            updates = sessions.push(block)
            decisions = gate.push(updates, tick)
            done = CLOCK()
            cpu.append((time.thread_time_ns() - cpu_start) / 1e6)
            cost = done - began
            dispatch = began - start if paced else max(deadline, last_ns)
            last_ns = dispatch + cost
            ready = math.ceil(last_ns / 1e6)
            feed.append((dispatch - deadline) / 1e6)
            compute.append(cost / 1e6)
            # All word evidence is provisional and time-stamped when first usable.
            for label, conf, guessed in decisions:
                alerts.append(
                    {
                        "label": label,
                        "heard": tick,
                        "ready": ready,
                        "final": False,
                        "confidence": conf,
                        "guessed": guessed,
                    }
                )
            out.write(
                json.dumps([tick, dispatch, cost, updates], separators=(",", ":"), allow_nan=False)
                + "\n"
            )
            if tick >= next_log or i == len(blocks) - 1:
                out.flush()
                print(
                    f"{tick / 1000:7.2f}s  {i + 1:5d}/{steps}  {100 * (i + 1) / steps:5.1f}%  "
                    f"alerts {len(alerts)}  last 15s mean {np.mean(compute[-188:]):.1f}ms  "
                    f"lag {feed[-1]:.1f}ms",
                    flush=True,
                )
                if monitor:
                    from detection.earlybird_progress import update

                    try:
                        update(
                            stage=2 if guesses else 1,
                            done=i + 1,
                            total=steps,
                            alerts=len(alerts),
                            audio=tick / 1000,
                            stamp=time.time(),
                        )
                    except OSError as exc:
                        print("Monitor unavailable", exc, flush=True)
                next_log += 15000
    trace = {
        "model": "Earlybird-29M",
        "revision": REVISION,
        "hashes": hashes,
        "samples": len(x),
        "pcmSha256": digest,
        "phaseMS": phase,
        "stepMS": 80,
        "hopSteps": HOP,
        "overlapSteps": WARM,
        "nextWordGuesses": guesses,
        "paced": paced,
        "startedUTC": started,
        "prepareMS": (start - begin) // 1_000_000,
        "lastHeard": tick,
        "elapsedMS": math.ceil(last_ns / 1e6),
        "wallMS": math.ceil((CLOCK() - start) / 1e6),
        "feedP99MS": float(np.percentile(feed, 99)),
        "feedMaxMS": max(feed),
        "computeMeanMS": float(np.mean(compute)),
        "computeP50MS": float(np.median(compute)),
        "computeP95MS": float(np.percentile(compute, 95)),
        "computeP99MS": float(np.percentile(compute, 99)),
        "computeMaxMS": max(compute),
        "computeOver80": int(np.sum(np.asarray(compute) > 80)),
        "cpuMeanMS": float(np.mean(cpu)),
        "cpuMedianMS": float(np.median(cpu)),
        "tickHash": hashlib.sha256(tickfile.read_bytes()).hexdigest(),
        "results": len(blocks),
        "os": platform.mac_ver()[0],
        "machine": platform.machine(),
        "python": platform.python_version(),
        "versions": {
            p: version(p) for p in ("torch", "transformers", "numpy", "tokenizers", "safetensors")
        },
        "params": sum(p.numel() for p in model.model.parameters()),
        "threads": torch.get_num_threads(),
        "alerts": alerts,
    }
    partial = dest.with_suffix(".partial")
    partial.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    partial.replace(dest)
    print("sealed", dest, "p50/p99", trace["computeP50MS"], trace["computeP99MS"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", type=int, choices=range(1, 81), default=20)
    parser.add_argument("--guesses", type=int, choices=[0, 2], default=0)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument(
        "--queued",
        action="store_true",
        help="Run unpaced and charge measured service time and one serial queue",
    )
    args = parser.parse_args()
    with wave.open(str(args.audio), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        audio = f.readframes(f.getnframes())
    record(audio, args.output, args.phase, args.guesses, not args.queued, args.monitor)
