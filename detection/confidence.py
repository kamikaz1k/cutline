"""Speaker-group paired intervals for model comparisons on the same recordings."""

import argparse
import json
from collections import Counter
import numpy as np

from matchbox.vocabulary import CLASSES
from .corpus import ROOT, write, dataset
from .score import predictions, output_path, pair


def ratios(x):
    targets, timed, samples, hits, early, false = x.T
    if np.any(targets <= 0) or np.any(timed <= 0) or np.any(samples <= 0):
        raise ValueError("An empty resample cannot be scored")
    return {
        "detected_pct": 100 * hits / targets,
        "timely_pct": 100 * early / timed,
        "false_hour": 57600000.0 * false / samples,
    }


def estimates(metrics):
    return {
        k: {
            "value": float(v[0]),
            "low": float(np.percentile(v[1:], 2.5)),
            "high": float(np.percentile(v[1:], 97.5)),
        }
        for k, v in metrics.items()
    }


def bootstrap(records, n_draws=10000, seed=7308):
    keys = sorted(next(iter(records.values()))["groups"])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=n_draws)
    weights = np.vstack([np.ones(len(keys)), weights])
    values = {}
    previous = None
    for name, rec in records.items():
        groups = rec["groups"]
        if sorted(groups) != keys:
            raise ValueError("Different groups")
        matrix = np.array(
            [
                [
                    groups[k].get(field, 0)
                    for field in (
                        "targets",
                        "timed_targets",
                        "clean_samples",
                        "hits",
                        "by500",
                        "clean_alarms",
                    )
                ]
                for k in keys
            ],
            dtype=np.float64,
        )
        if previous is not None and not np.array_equal(matrix[:, :3], previous):
            raise ValueError("Unpaired comparison")
        previous = matrix[:, :3]
        values[name] = ratios(weights @ matrix)
    deltas = {}
    for first, base in (
        ("balanced", "matchbox"),
        ("head", "matchbox"),
        ("strict", "matchbox"),
        ("assisted", "balanced"),
        ("staged", "blend"),
        ("stagedtext", "blendtext"),
        ("stagedtext", "staged"),
        ("bteach", "bplain"),
        ("compact", "staged"),
        ("compact", "matchbox"),
        ("int4_stagedtext", "stagedtext"),
        ("int4_balanced", "balanced"),
        ("stagedtext", "matchbox"),
        ("combo", "head"),
        ("head", "nemo80fast"),
        ("student", "labels"),
        ("student", "matchbox"),
        ("student", "head"),
    ):
        if first in values and base in values:
            deltas[first + "-minus-" + base] = estimates(
                {k: v - values[base][k] for k, v in values[first].items()}
            )
    return dict(
        seed=seed,
        resamples=n_draws,
        groups=len(keys),
        positive_groups=int((previous[:, 0] > 0).sum()),
        estimates={k: estimates(v) for k, v in values.items()},
        paired=deltas,
    )


def categories(rows, alerts):
    result = {k: Counter() for k in ("ordinary", "near", "extra")}
    words = {}
    for r in rows:
        events = alerts[r["id"]]
        if not r["labels"]:
            counts = result["ordinary" if r["kind"] == "ordinary" else "near"]
            counts.update(CLASSES[label] for label, _ in events)
            continue
        diff = Counter(c for c, _ in events) - Counter(r["labels"])
        result["extra"].update({CLASSES[i]: n for i, n in diff.items()})
        if not r["times"]:
            continue
        linked = pair(r, events)
        for i, (w, (on, off)) in enumerate(zip(r["words"], r["times"], strict=True)):
            counts = words.setdefault(w, Counter())
            counts.update(timed_targets=1)
            if i in linked:
                delta = linked[i] - on
                counts.update(
                    timed_hits=1,
                    by500=int(delta <= 500),
                    by500_reserve=int(delta <= 460),
                    before_end=int(linked[i] <= off),
                )
    return dict(result, words=words)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "matchbox",
            "nemo80fast",
            "nemo320fast",
            "head",
            "strict",
            "balanced",
            "combo",
            "assisted",
            "blend",
            "blendtext",
            "staged",
            "stagedtext",
            "bplain",
            "bteach",
            "compact",
            "labels",
            "student",
            "labelsstrict",
            "studentstrict",
        ],
    )
    args = p.parse_args()
    rows = dataset("test")
    for suffix in ("", "-reserve"):
        records = {}
        for name in args.models:
            file = ROOT / f"score-{name}-test{suffix}.json"
            records[name] = json.loads(file.read_text())
        result = bootstrap(records)
        write(ROOT / ("paired" + suffix + ".json"), result)
        print(
            "Paired",
            suffix,
            result["groups"],
            result["positive_groups"],
            result["paired"]["balanced-minus-matchbox"],
        )
    detail = {}
    for name in args.models:
        alerts = predictions(output_path("test", name), "early")
        if name.startswith("nemo") and name.endswith("fast"):
            alerts = {k: [[c, t - 80] for c, t in v] for k, v in alerts.items()}
        detail[name] = categories(rows, alerts)
        if sum(detail[name]["ordinary"].values()) != records[name]["clean_alarms"]:
            raise ValueError("Control count mismatch")
    write(ROOT / "breakdown.json", detail)


if __name__ == "__main__":
    main()
