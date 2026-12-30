"""Resumable CPU inference only. Match detection.replay's isolated 80 ms queue.

Use the frozen manifest in order. The decoder only receives mono PCM, never
the annotations. Retain the sparse hypotheses as well as the measured times.
"""

import argparse
import hashlib
import json
import time
import wave
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .earlybird_stream import HOP, REVISION, WARM, Alerts, Windows, block_stream, load
from .tokens import steps

ROOT = Path("artifacts/detection")
TARGET = ROOT / "replay/earlybird/podcasts"
MANIFEST = ROOT / "test.jsonl"
NEMO = ROOT / "replay/int4/podcasts"
BATCH = 30
CLOCK = time.perf_counter_ns
CPU_CLOCK = time.thread_time_ns


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def pcm(row):
    with wave.open(row["path"], "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        raw = f.readframes(f.getnframes())
    if len(raw) != row["samples"] * 2 or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"PCM changed for {row['id']}")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def process(x, model):
    sessions = Windows(model)
    gate = Alerts()
    backlog = 0
    events, times, costs, evidence, cpu = [], {}, [], [], []
    for i, block in enumerate(block_stream(x, steps(len(x)))):
        tick = 20 + i * 80
        cpu_start = CPU_CLOCK()
        before = CLOCK()
        updates = sessions.push(block)
        alerts = gate.push(updates, tick)
        duration = CLOCK() - before
        cpu.append(CPU_CLOCK() - cpu_start)
        costs.append(duration / 1e6)
        backlog = max(0, backlog - 80_000_000) + duration
        if any(w for _, w, _ in updates):
            evidence.append([tick, updates])
        for label, _, guessed in alerts:
            assert not guessed
            times[tick] = backlog / 1e6
            events.append([label, tick])
    return {
        "events": {"earlybird": events},
        "times": times,
        "evidence": evidence,
        "cpuNS": cpu,
    }, costs


def verify_order(rows):
    expected = json.loads((NEMO / "inputs.json").read_bytes())["order"]
    fields = ("id", "samples", "labels", "times", "sha256")
    data = [{k: r[k] for k in fields} for r in rows]
    assert hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == expected
    return expected


def manifest():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    return rows, verify_order(rows)


def run(folder, monitor=False):
    import torch

    rows, order = manifest()
    model, hashes = load()
    inputs = {
        "variant": "earlybird",
        "revision": REVISION,
        "weights": hashes,
        "order": order,
        "format": "bounded-live-1",
        "manifest": digest(MANIFEST),
        "adapter": digest(Path(__file__).with_name("earlybird_stream.py")),
        "runner": digest(Path(__file__)),
        "hop": HOP,
        "warm": WARM,
        "threads": torch.get_num_threads(),
        "guesses": 0,
        "packages": {
            p: version(p) for p in ["torch", "numpy", "transformers", "safetensors", "tokenizers"]
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "inputs.json"
    if source.exists():
        if json.loads(source.read_bytes()) != inputs:
            raise ValueError("Changed run. Use a new directory")
    else:
        write(source, inputs)
    nsteps = sum(steps(r["samples"]) for r in rows)
    started = time.monotonic()
    already = frames = hits = 0
    if monitor:
        from .earlybird_progress import PrefixScores, corpus

        preview = PrefixScores(rows, NEMO)
    with torch.inference_mode():
        # Discard the warmup. Construct a new stream at each recording boundary.
        process(np.zeros(6 * 16000, np.float32), model)
        for begin in range(0, len(rows), BATCH):
            batch = rows[begin : begin + BATCH]
            path = folder / f"live-{begin:05d}.json"
            timing = path.with_suffix(".npy")
            if path.exists():
                saved = json.loads(path.read_bytes())
                assert [r["id"] for r in saved["rows"]] == [r["id"] for r in batch]
                assert saved["timing"] == digest(timing) and saved["inputs"] == digest(source)
                already += sum(steps(r["samples"]) for r in batch)
                hits += sum(len(r["events"]["earlybird"]) for r in saved["rows"])
                if monitor:
                    preview.add(batch, path)
                continue
            results, costs = [], []
            for row in batch:
                item, service = process(pcm(row), model)
                hits += len(item["events"]["earlybird"])
                results.append(dict(id=row["id"], **item))
                costs.extend(service)
            np.save(timing, np.asarray(costs, dtype=np.float64), allow_pickle=False)
            write(path, {"timing": digest(timing), "inputs": digest(source), "rows": results})
            frames += len(costs)
            elapsed = time.monotonic() - started
            done = begin + len(batch)
            eta = round((nsteps - already - frames) * elapsed / frames)
            progress = {
                "updated": datetime.now(UTC).isoformat(),
                "clips": done,
                "total": len(rows),
                "steps": already + frames,
                "totalSteps": nsteps,
                "batches": 1 + begin // BATCH,
                "totalBatches": (len(rows) + BATCH - 1) // BATCH,
                "etaSeconds": eta,
                "alerts": hits,
                "batchMedianMS": round(float(np.median(costs)), 2),
                "meanWallPerStepMS": round(elapsed * 1000 / frames, 2),
            }
            write(folder / "progress.json", progress)
            if monitor:
                preview.add(batch, path)
                try:
                    corpus(progress, preview)
                except OSError as exc:
                    print("Monitor unavailable", exc, flush=True)
            print(
                f"{done}/{len(rows)} clips, {already + frames}/{nsteps} steps "
                f"({100 * (already + frames) / nsteps:.1f}%), batch {progress['batches']}/"
                f"{progress['totalBatches']}, mean {progress['meanWallPerStepMS']} ms, "
                f"{hits} alerts, remaining ~{eta / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=TARGET)
    parser.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    run(args.directory, monitor=args.monitor)
