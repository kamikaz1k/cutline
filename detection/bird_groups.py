"""Sensitivity to linked recordings. Reuse the locked test alerts without retuning."""

from collections import Counter, defaultdict

import numpy as np

from .bird_data import BUDGETS, PILOT, manifest, read
from .bird_end import exposure
from .bird_recovery import outputs
from .bird_score import false_rate_interval
from .earlybird_corpus import NEMO, verify_order, write
from .earlybird_metrics import targets
from .earlybird_snapshot import collect
from .phone_alignment import anchors

SERIAL = PILOT / "serial"
METHODS = ("early", "nemo")


def totals(groups):
    bucket = Counter()
    for c in groups:
        bucket.update(c)
    return bucket


def gap(s):
    return 100 * (s["earlyAccepted"] - s["nemoAccepted"]) / s["n"]


def analyze(groups):
    ordered = sorted(groups, key=lambda x: -x["n"])
    assert len(ordered) > 3
    rng = np.random.default_rng(146599)
    data = np.asarray(
        [
            [
                q["n"],
                q["earlyAccepted"] - q["nemoAccepted"],
                q["earlyOpen"] - q["nemoOpen"],
                q["earlyPast"] - q["nemoPast"],
            ]
            for q in ordered
        ],
        np.float64,
    )
    ix = rng.integers(0, len(data), size=(5000, len(data)))
    sample = data[ix].sum(axis=1)
    diffs = sample[:, 1:] * np.array([100.0, 100.0, 1.0]) / sample[:, :1]
    intervals = np.percentile(diffs, [2.5, 97.5], axis=0).T.tolist()
    leave_one = [gap(totals(ordered[:j] + ordered[j + 1 :])) for j in range(len(ordered))]
    return {
        "groups": len(ordered),
        "total": totals(ordered),
        "largest": [q["n"] for q in ordered[:3]],
        "omitLargest": totals(ordered[1:]),
        "omitTopThree": totals(ordered[3:]),
        "leaveOneGapRange": [min(leave_one), max(leave_one)],
        "equalGroupPct": {
            k: float(100 * np.mean([q[k + "Accepted"] / q["n"] for q in ordered])) for k in METHODS
        },
        "paired95": dict(zip(("acceptedPoints", "openPoints", "pastMS"), intervals, strict=True)),
    }


def study():
    rows = manifest("test")
    links = anchors(rows)
    lookup = {r["id"]: r for r in rows}
    dest = SERIAL / "prefix-10610"
    report = read(dest / "report.json")
    assert report["order"] == verify_order(rows)
    data = {}
    counts = {}
    aliases = [dict(r, recording=r["speaker"]) for r in rows]
    assert all(r["group_known"] for r in rows)
    for name, folder, label in [("early", SERIAL, "pilot"), ("nemo", NEMO, "stagedtext")]:
        raw, cost = collect(folder, [label], set(lookup), lookup)
        data[name] = (raw[label], cost)
        counts[name] = [len(raw[label][r["id"]]) for r in rows]
    out = {
        "order": report["order"],
        "control": {k: false_rate_interval(aliases, counts, k) for k in ("ordinary", "confusable")},
        "budgets": {},
    }
    for ms in BUDGETS:
        scores = {k: targets(rows, links, *data[k], ms) for k in METHODS}
        groups = defaultdict(Counter)
        cache = {}
        for a, b in zip(scores["early"], scores["nemo"], strict=True):
            assert all(a[x] == b[x] for x in ("start", "end", "word", "clip", "first"))
            row = lookup[a["clip"]]
            if row["id"] not in cache:
                cache[row["id"]] = {k: outputs(row, data[k], ms) for k in METHODS}
            stat = groups[row["speaker"]]
            stat["n"] += 1
            for k, word in zip(METHODS, (a, b), strict=True):
                stat[k + "Accepted"] += int(word["accepted"])
                cuts = cache[row["id"]][k]
                remains = exposure(a["start"], a["end"], a["first"] or a["start"], cuts)
                stat[k + "Open"] += remains["playOpen"]
                stat[k + "Past"] += remains["playBeyondMS"]
        result = analyze(list(groups.values()))
        for key in METHODS:
            reference = report["endings"][key]["fixed"][str(ms)]
            for label, metric in [
                ("Accepted", "accepted"),
                ("Open", "playOpen"),
                ("Past", "playBeyondMS"),
            ]:
                assert result["total"][key + label] == reference[metric]
        out["budgets"][ms] = result
        print(
            ms,
            result["groups"],
            result["largest"],
            result["paired95"],
            result["equalGroupPct"],
            result["leaveOneGapRange"],
            result["omitTopThree"],
            flush=True,
        )
    write(dest / "groups.json", out)


if __name__ == "__main__":
    study()
