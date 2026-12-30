"""Run the frozen deployment presets on independent test sets. No tuning here."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import records
from .evaluate import detect, match, metrics
from .selection import ordered_scores
from .model import restore
from .stream import Policy
from .vocabulary import LABEL

BASE = Path("artifacts/matchbox")
SETS = ["kokoro", "expressive", "cv-adapt", "conversation", "interviews", "libri", "calls"]


def evaluate_set(data, policy):
    cases = []
    result = metrics(data, policy, cases=cases)
    latencies = []
    aligned = []
    groups = {}
    for row, events in data:
        targets = [
            (round(e["start"] * 1000), round(e["end"] * 1000), LABEL[e["word"]]) for e in row["events"]
        ]
        matched = match(targets, events)
        latencies.extend(
            event.seen_ms - targets[i][0] + policy.reserve_ms for i, event in matched.items()
        )
        for i, ref in enumerate(row["events"]):
            if ref.get("alignment_score", 0) >= 0.5:
                aligned.append(int(i in matched))
        key = row.get("recording")
        if key:
            groups.setdefault(key, []).append((row, events))
    if latencies:
        result["decision_budget_ms"] = {
            str(p): float(np.percentile(latencies, p)) for p in (50, 95, 99, 100)
        }
    if aligned:
        result["alignment_score_at_least_half"] = dict(n=len(aligned), matched=sum(aligned))
    if groups:
        result["recordings"] = {}
        for key, items in groups.items():
            r = metrics(items, policy, delays=[500])
            result["recordings"][key] = dict(
                targets=r["targets"],
                matched=r["matched"],
                matched_full=r["delays"][500].get("matched_full", 0),
                clean_h=r["clean_hours"],
                false_masks=r["delays"][500].get("false_masks", 0),
            )
    return result, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/matchbox/detector.pt"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--reviewed", type=Path, help="Measure just the test split of a local, reviewed batch"
    )
    p.add_argument(
        "--include-local", action="store_true", help="Score separately tagged, approximate local probes"
    )
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    views = checkpoint["views"]
    identifier = hashlib.sha256(args.model.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    model, front, right = restore(args.model, views)
    # The checkpoint embeds both settings, determined only from validation.
    summary = dict(
        model=checkpoint["source_checkpoint"],
        sha256=identifier,
        views=views,
        right=right,
        policies=checkpoint["policies"],
        split="test",
        sets={},
    )
    if args.reviewed and args.include_local:
        p.error("Use --reviewed separately from --include-local")
    folder = args.out or (args.reviewed / "measurement" if args.reviewed else BASE / "frozen")
    folder.mkdir(exist_ok=True, parents=True)
    datasets = ["reviewed"] if args.reviewed else SETS + (["stress"] if args.include_local else [])
    for name in datasets:
        start = time.monotonic()
        rows = list(records(args.reviewed or BASE / name, "test"))
        if not rows:
            raise ValueError("Missing " + name)
        # Keep long uninterrupted calls serial to bound the downmix buffers.
        workers = 1 if name == "calls" else args.workers
        computed = list(ordered_scores(rows, model, front, right, workers))
        summary["sets"][name] = {}
        for key, settings in checkpoint["policies"].items():
            policy = Policy(**settings)
            items = [(r, detect(prob, right, policy)) for r, prob in computed]
            result, cases = evaluate_set(items, policy)
            summary["sets"][name][key] = result
            (folder / (name + "-" + key + "-cases.json")).write_text(json.dumps(cases) + "\n")
            main_setting = result["delays"][500]
            print(
                name,
                key,
                "matched",
                result["matched"],
                "/",
                result["targets"],
                "full",
                main_setting.get("matched_full", 0),
                "false/h",
                main_setting.get("false_per_hour"),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        (folder / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Finished", folder / "results.json", flush=True)


if __name__ == "__main__":
    main()
