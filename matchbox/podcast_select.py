"""Calibrate all podcast models with identical clean-speech constraints on dev only."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from scipy.ndimage import minimum_filter1d
import torch

from .data import records
from .evaluate import detect, metrics
from .model import restore
from .podcast_report import WORK, live, write
from .selection import BASE, development_predictions
from .stream import Policy

VALIDATION = WORK / "validation"
MODELS = Path("models/matchbox")
VIEWS = 6
THRESHOLDS = (
    0.55,
    0.65,
    0.75,
    0.85,
    0.90,
    0.95,
    0.975,
    0.98,
    0.99,
    0.995,
    0.998,
    0.999,
    0.9995,
    0.9998,
    0.9999,
    0.99995,
    0.99999,
)
LENGTHS = (3, 5, 8, 12, 16)
GRID = [Policy(t, h, 170, 160, 10) for h in LENGTHS for t in THRESHOLDS]
WEIGHTS = {"podcast": 0.65, "interviews": 0.20, "cv-adapt": 0.10, "kokoro": 0.05}
POOLS = ("podcast", "interviews", "cv-adapt", "kokoro", "libri")
RUNS = ("phonetic", "nv-control", "nv-warm", "nv-full", "nv-context", "nv-refine", "nv-timing")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upper_bounds(probabilities):
    # If no run of H adjacent frames reaches T, the full gate cannot fire
    # even if a different label wins every frame. Never skip a possible hit.
    trace = probabilities[:, 1:].max(axis=1)
    return {
        h: float(minimum_filter1d(trace, h, mode="constant", cval=0.0).max())
        for h in LENGTHS
    }


def summarize(items, policy):
    result = metrics(items, policy, delays=[500])
    data = result["delays"][500]
    return dict(
        targets=result["targets"],
        matched=result["matched"],
        full=data.get("matched_full", 0),
        clean_h=result["clean_hours"],
        false=data.get("false_masks", 0),
        false_ms=data.get("false_ms", 0),
        excess_ms=data.get("excess_ms", 0),
    )


def development(checkpoint, legacy_only=False, workers=1):
    if checkpoint.resolve().parent != MODELS.resolve():
        raise ValueError("Pass checkpoints from models/matchbox")
    out = VALIDATION / checkpoint.stem
    out.mkdir(exist_ok=True, parents=True)
    model, front, right = restore(checkpoint, VIEWS)
    fingerprint = sha(checkpoint)
    choices = [
        dict(
            model=checkpoint.stem,
            sha256=fingerprint,
            views=VIEWS,
            right=right,
            policy=asdict(policy),
            sets={},
        )
        for policy in GRID
    ]
    start = time.monotonic()
    recipe = RUNS.index(checkpoint.stem) if checkpoint.stem in RUNS else -1
    for pool_id, name in enumerate(POOLS):
        if legacy_only and name == "podcast":
            continue
        rows = list(records(BASE / name, "dev"))
        if not rows:
            raise ValueError("Missing development data for " + name)

        def report(scored, settings=0):
            if not legacy_only:
                live(calibration=dict(
                    done=pool_id * len(GRID) + settings,
                    total=len(GRID) * len(POOLS),
                    recipe=recipe,
                    pool=pool_id,
                    scored=scored,
                    clips=len(rows),
                ))

        report(0)
        predictions = development_predictions(
            rows, out / f"{name}.npz", checkpoint, model, front, right, progress=report, workers=workers
        )
        # Separate random controls from the extra near-miss sample.
        enriched = [
            (r, p, upper_bounds(p))
            for r, p in predictions
            if name != "podcast" or r["kind"] != "confusable"
        ]
        print(
            checkpoint.name,
            name,
            len(enriched),
            "scored",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        for i, (entry, policy) in enumerate(zip(choices, GRID), 1):
            items = [
                (
                    r,
                    detect(p, right, policy)
                    if bounds[policy.hits] >= policy.threshold
                    else [],
                )
                for r, p, bounds in enriched
            ]
            entry["sets"][name] = summarize(items, policy)
            if not legacy_only and (i % 5 == 0 or i == len(GRID)):
                report(len(rows), i)
        print(
            checkpoint.name,
            name,
            "grid",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if legacy_only:
        (out / "legacy-grid.json").write_text(json.dumps(choices, indent=2) + "\n")
        return
    for entry in choices:
        sets = entry["sets"]
        entry["podcast_false_per_hour"] = (
            sets["podcast"]["false"] / sets["podcast"]["clean_h"]
        )
        other = [sets["interviews"], sets["libri"]]
        entry["legacy_false_per_hour"] = sum(s["false"] for s in other) / sum(
            s["clean_h"] for s in other
        )
        entry["false_per_hour"] = max(
            entry["podcast_false_per_hour"], entry["legacy_false_per_hour"]
        )
        entry["score"] = sum(
            w * sets[name]["full"] / sets[name]["targets"]
            for name, w in WEIGHTS.items()
        )
    (out / "grid.json").write_text(json.dumps(choices, indent=2) + "\n")
    for limit in (1, 3, 6, 12, 30):
        entry = best(choices, limit)
        if entry:
            a = entry["sets"]["podcast"]
            if limit == 6:
                write(out / "preview.json", dict(
                    full=a["full"], targets=a["targets"], score=entry["score"],
                    false_per_hour=entry["podcast_false_per_hour"],
                    legacy_false_per_hour=entry["legacy_false_per_hour"],
                ))
            print(
                checkpoint.name,
                limit,
                "score",
                round(entry["score"], 4),
                "full",
                a["full"],
                a["targets"],
                "false/h",
                round(entry["podcast_false_per_hour"], 3),
                round(entry["legacy_false_per_hour"], 3),
                entry["policy"],
                flush=True,
            )
    return choices


def best(choices, limit):
    eligible = [c for c in choices if c["false_per_hour"] <= limit]

    def rank(c):
        cuts = sum(c["sets"][s]["false"] for s in ("podcast", "interviews", "libri"))
        return (
            c["score"],
            -cuts,
            -c["right"],
            -c["false_per_hour"],
            c["policy"]["threshold"],
        )

    return max(eligible, key=rank, default=None)


def choose(choices):
    preview = best(choices, 6)
    if not preview:
        raise ValueError("No preview candidate meets both development ceilings")
    quiet = best(
        [
            c
            for c in choices
            if c["model"] == preview["model"]
            and c["policy"]["threshold"] >= preview["policy"]["threshold"]
            and c["policy"]["hits"] >= preview["policy"]["hits"]
            and c["false_per_hour"] <= preview["false_per_hour"]
        ],
        1,
    )
    if not quiet:
        raise ValueError("No compatible quiet candidate")
    return dict(preview=preview, quiet=quiet)


def freeze(checkpoints):
    models = {}
    for checkpoint in checkpoints:
        rows = json.loads((VALIDATION / checkpoint.stem / "grid.json").read_text())
        fingerprint = sha(checkpoint)
        if len(rows) != len(GRID) or any(
            r["model"] != checkpoint.stem
            or r["sha256"] != fingerprint
            or r["views"] != VIEWS
            or r["policy"] != asdict(p)
            or set(r["sets"]) != set(POOLS)
            for r, p in zip(rows, GRID)
        ):
            raise ValueError("Incomplete or out of date grid")
        models[checkpoint.stem] = rows
    if "phonetic" not in models or len(models) < 2:
        raise ValueError("Include the first model and at least one fine-tune")
    incumbent = choose(models.pop("phonetic"))
    result = choose([r for m in models.values() for r in m])
    audit = json.loads((BASE / "podcast/audit.json").read_text())
    report = result | dict(
        recalibrated=incumbent,
        weights=WEIGHTS,
        alternatives={k: best(v, 6) for k, v in models.items()},
        manifests={k: s["manifest_sha256"] for k, s in audit["splits"].items()},
        protocol=sha(Path("docs/PODCAST_PROTOCOL.md")),
        split_audit=sha(Path("docs/PODCAST_SPLIT_AUDIT.md")),
    )
    dest = VALIDATION / "selection.json"
    body = json.dumps(report, indent=2) + "\n"
    if dest.exists() and dest.read_text() != body:
        raise ValueError("A selection is already frozen in this workspace")
    dest.write_text(body)
    print(dest, sha(dest))
    for key in ("preview", "quiet"):
        print(key, report[key]["model"], report[key]["policy"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument(
        "--freeze",
        action="store_true",
        help="Select only from completed validation grids",
    )
    opts.add_argument(
        "--legacy-only",
        action="store_true",
        help="Exercise scorer before podcast preparation finishes",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.checkpoints)
    else:
        for checkpoint in args.checkpoints:
            development(checkpoint, args.legacy_only, args.workers)


if __name__ == "__main__":
    main()
