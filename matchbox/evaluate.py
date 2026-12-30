"""Measure event identity, actual audible coverage, collateral damage and latency.

Dense batched inference is equivalent to sliding-window inference in eval mode
because every frame uses the same finite receptive field. Each output is
released only when its 20 ms inference block could have completed.
"""

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly
from scipy.optimize import linear_sum_assignment

from .data import example, records
from .model import restore
from .stream import Gate, Policy, STEP, first_seen_ms, event_summary, proposals
from .vocabulary import LABEL, RATE

DELAYS = (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 750, 1000)


def detect(probs, right, policy):
    if probs[:, 1:].max() < policy.threshold:
        return []
    gate = Gate(policy)
    first = first_seen_ms(right)
    for frame, p in enumerate(probs):
        gate.push(frame, first + frame // STEP * 20, p)
    return gate.events


def union(spans):
    merged = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def match(targets, events):
    """Maximize correct one-to-one matches first, then temporal overlap."""
    if not targets or not events:
        return {}
    cost = np.zeros((len(targets), len(events)))
    for i, (a, b, label) in enumerate(targets):
        for j, e in enumerate(events):
            if e.label != label:
                continue
            c, d = e.frame * 10, (e.end_frame + 1) * 10
            common = overlap(a, b, c, d)
            if common:
                cost[i, j] = len(targets) + common / (b - a + d - c - common)
    a, b = linear_sum_assignment(-cost)
    return {int(i): events[j] for i, j in zip(a, b) if cost[i, j] > 0}


def metrics(items, policy, delays=DELAYS, cases=None):
    totals = Counter()
    stats = {d: Counter() for d in delays}
    latency, needed, per_class = [], [], {}
    for row, events in items:
        targets = [
            (round(t["start"] * 1000), round(t["end"] * 1000), LABEL[t["word"]]) for t in row["events"]
        ]
        matched = match(targets, events)
        target_regions = union((a, b) for a, b, _ in targets)
        duration = row["seconds"]
        totals.update(
            clips=1,
            seconds=duration,
            targets=len(targets),
            matched=len(matched),
            target_ms=sum(b - a for a, b, _ in targets),
            triggers=len(events),
            unmatched_triggers=len(events) - len(matched),
        )
        if not targets:
            totals.update(clean_seconds=duration, clean_clips=1)
        for i, (a, b, label) in enumerate(targets):
            ct = per_class.setdefault(label, Counter())
            ct.update(targets=1, matched=int(i in matched))
            if i in matched:
                t = matched[i].seen_ms
                latency.append(t - a)
                needed.append(t - a + policy.reserve_ms)
        if not targets and not events:
            continue
        for delay in delays:
            masks = union(
                (start, min(end, round(duration * 1000)))
                for start, end in (r for e in events for r in proposals(e, policy, delay))
            )
            total_mask = sum(b - a for a, b in masks)
            leaked = [b - a - sum(overlap(a, b, c, d) for c, d in masks) for a, b, _ in targets]
            covered = sum(overlap(a, b, c, d) for a, b in target_regions for c, d in masks)
            stats[delay].update(
                fully_masked=sum(gap == 0 for gap in leaked),
                matched_full=sum(gap == 0 and i in matched for i, gap in enumerate(leaked)),
                leaked_ms=sum(leaked),
                excess_ms=total_mask - covered,
                false_masks=len(masks) if not targets else 0,
                false_ms=total_mask if not targets else 0,
                masked_ms=total_mask,
            )
            if cases is not None and delay == 500:
                cases.append(
                    dict(
                        clip=row.get("case", row["path"].stem),
                        targets=targets,
                        matched=list(matched),
                        events=[event_summary(e) for e in events],
                        masks_ms=masks,
                        leak_ms=leaked,
                    )
                )
    summary = dict(totals)
    summary.update(
        recall=totals["matched"] / totals["targets"] if totals["targets"] else None,
        per_class=per_class,
        clean_hours=totals["clean_seconds"] / 3600,
        matched_onset_to_decision_ms={
            str(p): round(float(np.percentile(latency, p)), 2) for p in (50, 95, 99, 100)
        }
        if latency
        else {},
        delays={},
    )
    for delay, c in stats.items():
        summary["delays"][delay] = dict(
            **c,
            false_per_hour=c["false_masks"] * 3600 / totals["clean_seconds"]
            if totals["clean_seconds"]
            else None,
            target_audio_covered=(totals["target_ms"] - c["leaked_ms"]) / totals["target_ms"]
            if totals["target_ms"]
            else None,
            full_rate=c["fully_masked"] / totals["targets"] if totals["targets"] else None,
            matched_full_rate=c["matched_full"] / totals["targets"] if totals["targets"] else None,
            late_matches=sum(n > delay for n in needed),
        )
    return summary


def dense_probs(x, model):
    return model(x.reshape(-1, 64, x.shape[-1])).mean(0).softmax(0).T.contiguous().numpy()


def call_scores(file, model, front, right, seconds=20):
    """Score continuous stereo calls using overlapping chunks, without
    resetting the detector or creating artificial silence at chunk edges.
    Two seconds on each side exceeds the full receptive field and FIR support.
    """
    parts = []
    with sf.SoundFile(file) as stream:
        sr = stream.samplerate
        for i in range(0, len(stream), sr * seconds):
            lo = max(0, i - sr * 2)
            hi = min(len(stream), i + (seconds + 2) * sr)
            stream.seek(lo)
            x = stream.read(hi - lo, dtype="float32", always_2d=True).mean(axis=1)
            samples = resample_poly(x, RATE, sr)
            features, _ = example({"events": []}, front, right, samples)
            offset = (i - lo) * 100 // sr
            parts.append(dense_probs(features, model)[offset : offset + 100 * seconds].copy())
        n = math.ceil(len(stream) * 100 / sr)
    probs = np.concatenate(parts)
    if len(probs) != n:
        raise ValueError(f"Expected {n} frames, got {len(probs)} for {file}")
    return probs


@torch.inference_mode()
def scores(rows, model, front, right):
    for row in rows:
        if row.get("source") == "DataHive":
            yield row, call_scores(row["path"], model, front, right)
        else:
            x, _ = example(row, front, right)
            yield row, dense_probs(x, model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--sets", nargs="+", default=["kokoro", "libri"])
    p.add_argument("--root", type=Path, default=Path("artifacts/matchbox"))
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--hits", type=int, default=3)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--views", type=int, choices=(1, 6), default=1)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.sweep and args.split != "dev":
        p.error("Tune settings on dev only")
    if "cv" in args.sets and torch.load(args.model, map_location="cpu", weights_only=True).get(
        "human_supervision"
    ):
        p.error("This checkpoint saw CV clips. Use only the cv-adapt test partition.")
    torch.set_num_threads(1)
    model, front, right = restore(args.model, args.views)
    folder = args.out or args.root / (args.model.stem + ("-six" if args.views == 6 else ""))
    folder.mkdir(exist_ok=True, parents=True)
    policies = (
        [Policy(args.threshold, args.hits)]
        if not args.sweep
        else [
            Policy(threshold, hits)
            for threshold in (0.65, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
            for hits in (3, 5, 8)
        ]
    )
    for name in args.sets:
        rows = list(records(args.root / name, args.split))
        if not rows:
            p.error("No records in " + name)
        start = time.monotonic()
        computed = list(scores(rows, model, front, right))
        report = dict(
            model=args.model.name,
            views=args.views,
            right=right,
            split=args.split,
            dataset=name,
            policies=[],
        )
        print(name, len(rows), "scored in", round(time.monotonic() - start, 2), flush=True)
        for policy in policies:
            items = [(r, detect(probs, right, policy)) for r, probs in computed]
            cases = [] if not args.sweep else None
            result = metrics(items, policy, delays=[500] if args.sweep else DELAYS, cases=cases)
            print(
                policy.threshold,
                policy.hits,
                result["matched"],
                "/",
                result["targets"],
                "full",
                result["delays"][500].get("fully_masked", 0),
                "false/h",
                result["delays"][500]["false_per_hour"],
                flush=True,
            )
            report["policies"].append(dict(policy=asdict(policy), **result))
            if cases is not None:
                (folder / f"{name}-{args.split}-cases.json").write_text(json.dumps(cases))
        (folder / f"{name}-{args.split}{'-sweep' if args.sweep else ''}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
