"""Select the demo and quiet settings from validation predictions only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import records
from .evaluate import detect, metrics, scores
from .model import restore
from .stream import Policy

BASE = Path("artifacts/matchbox")
DATASETS = ("kokoro", "cv-adapt", "libri", "interviews")
GRID = [
    Policy(t, h, 170, 160)
    for t in (0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999)
    for h in (3, 5, 8, 12)
]


def ordered_scores(rows, model, front, right, workers=1):
    """Independent CPU forwards, with stable output order and bounded queued work."""
    if workers == 1:
        yield from scores(rows, model, front, right)
        return
    if not 1 < workers <= 8 or model.training or next(model.parameters()).device.type != "cpu":
        raise ValueError("Parallel prediction needs 2–8 workers and an evaluation model on CPU")

    def one(row):
        return next(scores([row], model, front, right))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(rows), 128):
            yield from pool.map(one, rows[i : i + 128])


def development_predictions(rows, path, checkpoint, model, front, right, progress=None, workers=1):
    """Cache only validation posteriors. Invalidate when inputs or code change."""
    fingerprint = hashlib.sha256(checkpoint.read_bytes())
    for src in ("model.py", "data.py", "evaluate.py"):
        fingerprint.update(Path(__file__).with_name(src).read_bytes())
    for row in rows:
        st = row["path"].stat()
        fingerprint.update(str((row, st.st_size, st.st_mtime_ns)).encode())
    expected = fingerprint.hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["digest"]) == expected:
                if progress:
                    progress(len(rows))
                return list(zip(rows, np.split(saved["scores"], saved["offsets"])))
    results = []
    for pair in ordered_scores(rows, model, front, right, workers):
        results.append(pair)
        if progress and (len(results) % 100 == 0 or len(results) == len(rows)):
            progress(len(results))
    outputs = [p for _, p in results]
    temp = path.with_suffix(".partial.npz")
    np.savez(
        temp,
        scores=np.concatenate(outputs),
        offsets=np.cumsum(list(map(len, outputs)))[:-1],
        digest=expected,
    )
    temp.replace(path)
    return results


def evaluate_dev(checkpoint, views):
    out = BASE / "validation" / (checkpoint.stem + f"-x{views}")
    out.mkdir(exist_ok=True, parents=True)
    model, front, right = restore(checkpoint, views)
    choices = [
        dict(model=checkpoint.stem, views=views, right=right, policy=asdict(p), sets={}) for p in GRID
    ]
    begin = time.monotonic()
    for name in DATASETS:
        rows = list(records(BASE / name, "dev"))
        if not rows:
            raise ValueError(f"Missing {name} validation data")
        preds = development_predictions(rows, out / (name + ".npz"), checkpoint, model, front, right)
        print(
            checkpoint.stem, name, "scored", len(rows), round(time.monotonic() - begin, 2), flush=True
        )
        for entry, policy in zip(choices, GRID):
            items = [(row, detect(prob, right, policy)) for row, prob in preds]
            result = metrics(items, policy, delays=[250, 500])
            detail = result["delays"][500]
            entry["sets"][name] = dict(
                targets=result["targets"],
                matched=result["matched"],
                full=detail.get("matched_full", 0),
                full250=result["delays"][250].get("matched_full", 0),
                clean_h=result["clean_hours"],
                false=detail.get("false_masks", 0),
                false_ms=detail.get("false_ms", 0),
                excess=detail.get("excess_ms", 0),
                triggers=result["triggers"],
            )
    for entry in choices:
        s = entry["sets"]
        neg = [s["libri"], s["interviews"]]
        entry["false_per_hour"] = sum(n["false"] for n in neg) / sum(n["clean_h"] for n in neg)
        entry["score"] = sum(
            w * s[name]["full"] / s[name]["targets"]
            for w, name in ((0.5, "interviews"), (0.25, "cv-adapt"), (0.25, "kokoro"))
        )
    (out / "grid.json").write_text(json.dumps(choices, indent=2) + "\n")
    return choices


def best(choices, ceiling):
    options = [c for c in choices if c["false_per_hour"] <= ceiling]
    if options:
        return max(options, key=lambda c: (c["score"], -c["false_per_hour"], -c["right"]))
    return None


def choose(choices):
    for entry in choices:
        if entry["sets"].keys() != set(DATASETS):
            raise ValueError("Incomplete validation")
    balanced = best(choices, 6.0)
    if not balanced:
        raise ValueError("No eligible preview settings")
    # In this pilot a single CV word shifts the blended score by >1 percentage
    # point. Within that resolution prefer the model that covers spontaneous
    # interview speech. Apply this to all candidates, before opening test data.
    resolution = 0.25 / balanced["sets"]["cv-adapt"]["targets"]
    close = [
        c
        for c in choices
        if c["false_per_hour"] <= 6.0 and c["score"] >= balanced["score"] - resolution
    ]
    selected = max(
        close, key=lambda c: (c["sets"]["interviews"]["full"], c["score"], -c["false_per_hour"])
    )
    # Quiet mode changes thresholds on the same installed model.
    subset = [
        c
        for c in choices
        if c["model"] == selected["model"]
        and c["views"] == selected["views"]
        and c["false_per_hour"] <= selected["false_per_hour"]
        and c["policy"]["threshold"] >= selected["policy"]["threshold"]
        and c["policy"]["hits"] >= selected["policy"]["hits"]
    ]
    quiet = best(subset, 1.0)
    return dict(preview=selected, quiet=quiet, highest_blended=balanced, tie_resolution=resolution)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--views", type=int, choices=(1, 6), default=6)
    p.add_argument("--select", action="store_true", help="Combine existing validation grids")
    args = p.parse_args()
    torch.set_num_threads(1)
    all_choices = []
    for checkpoint in args.checkpoints:
        directory = BASE / "validation" / (checkpoint.stem + f"-x{args.views}")
        if args.select:
            choices = json.loads((directory / "grid.json").read_text())
        else:
            choices = evaluate_dev(checkpoint, args.views)
        all_choices += choices
        for bound in (1, 6):
            c = best(choices, bound)
            print(checkpoint.stem, bound, "/h", json.dumps(c), flush=True)
    if args.select:
        result = choose(all_choices)
        (BASE / "validation/selection.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Selected", result["preview"]["model"], result["preview"]["policy"])


if __name__ == "__main__":
    main()
