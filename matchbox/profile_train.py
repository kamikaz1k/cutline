"""Measure the exact training loop on prepared examples. Writes no checkpoint.

Alternate scheduling modes on the same training crops. The two modes must
produce identical losses and weights. The first few steps in each pass
include cold graph dispatch and are excluded from throughput estimates.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
import time

import numpy as np
import torch

from .model import Matchbox
from .prepared import read
from .train import optimizer, run_batches


@dataclass
class Trial:
    scheduling: str
    batches: int
    seconds: float
    steps_per_s: float
    cpu_batch_ms: float
    dispatch_ms: float
    synchronization_ms: float
    peak_metal_mib: float
    fingerprint: str


class Trace:
    def __init__(self):
        self.losses = []
        self.peak = 0

    def step(self, epoch, training, batch, mean, loss, rate):
        self.losses.append(loss)
        self.peak = max(self.peak, torch.mps.driver_allocated_memory())


def run(examples, settings, steps, skip, pipeline, initial):
    args = SimpleNamespace(
        pipeline=pipeline,
        gate_loss=settings.gate_loss,
        batch=64,
        width=256,
        focus=0.85,
        right=24,
        teacher=0.12,
        device="mps",
        epochs=12,
        lr_scale=0.16,
    )
    random.seed(2718)
    torch.manual_seed(2718)
    model = Matchbox()
    model.load_state_dict(initial)
    model.to("mps")
    opt, head, _, weight = optimizer(model, args)
    monitor = Trace()
    indices = list(range(len(examples)))
    random.shuffle(indices)
    steps = min(steps, len(indices) // args.batch)
    if steps <= skip:
        raise ValueError("Need more steps than the warmup")
    profile = []
    torch.mps.synchronize()
    start = time.monotonic()
    run_batches(
        model,
        head,
        opt,
        weight,
        examples,
        indices[: steps * args.batch],
        args,
        True,
        monitor,
        1,
        profile=profile,
    )
    torch.mps.synchronize()
    elapsed = time.monotonic() - start
    digest = hashlib.sha256(np.asarray(monitor.losses, dtype=np.float64).tobytes())
    for m in (model, head):
        for x in m.state_dict().values():
            digest.update(x.cpu().numpy().tobytes())
    ts = np.array(profile[skip:])
    prep, prior, dispatch, wait = ts.mean(0) * 1000
    return Trial(
        "overlapped" if pipeline else "sequential",
        len(ts),
        round(elapsed, 3),
        round(len(ts) / ts.sum(), 3),
        round(prep, 3),
        round(dispatch, 3),
        round(prior + wait, 3),
        round(monitor.peak / 2**20, 1),
        digest.hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("models/matchbox/nv-full.pt"))
    p.add_argument("--gate-loss", type=float, default=0)
    p.add_argument("--steps", type=int, default=68)
    p.add_argument("--skip", type=int, default=8)
    p.add_argument("--output", type=Path)
    settings = p.parse_args()
    torch.set_num_threads(3)
    torch.mps.set_per_process_memory_fraction(
        min(1.0, 1856 * 2**20 / torch.mps.recommended_max_memory())
    )
    initial = torch.load(settings.checkpoint, map_location="cpu", weights_only=True)["weights"]
    manifest = json.loads((settings.folder / "ready.json").read_text())
    handle, (train, _) = read(settings.folder, manifest["key"])
    trials = []
    try:
        # Populate the OS page cache for every crop before timing either
        # scheduling mode. Keep this pass out of the measured trials.
        warmup = run(train, settings, settings.steps, settings.skip, False, initial)
        print("Warmup complete", warmup.seconds, flush=True)
        torch.mps.empty_cache()
        for pipeline in (False, True, True, False):
            trial = run(train, settings, settings.steps, settings.skip, pipeline, initial)
            trials.append(trial)
            print(trial, flush=True)
            torch.mps.empty_cache()
    finally:
        handle.close()
    rates = {
        k: float(np.mean([t.steps_per_s for t in trials if t.scheduling == k]))
        for k in ("sequential", "overlapped")
    }
    same = all(t.fingerprint == warmup.fingerprint for t in trials)
    report = dict(
        feature_key=manifest["key"],
        gate_loss=settings.gate_loss,
        skip=settings.skip,
        trials=[asdict(t) for t in trials],
        identical=same,
        throughput_ratio=rates["overlapped"] / rates["sequential"],
    )
    if settings.output:
        settings.output.write_text(json.dumps(report, indent=2) + "\n")
    print(rates, "identical:", same, "throughput ratio", report["throughput_ratio"])
    if not same:
        raise ValueError("Batch traces differ. Check determinism before enabling overlap.")


if __name__ == "__main__":
    main()
