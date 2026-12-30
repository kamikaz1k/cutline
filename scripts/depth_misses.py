"""Trace the outcome of each frozen primary decision without searching for new rules."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from detection.cadence.realtime import batch_events
from detection.cadence.score import Playback
from detection.depth.common import read, sha, write
from detection.depth.controls import COSTS
from detection.depth.evaluate import locked, lockfile, result_folder
from detection.depth.predict import scores
from detection.depth.report import main_rows
from detection.nemotune.precision import start_ms
from detection.recovery.evaluate import same_words
from detection.student.evaluate import incumbent
from scripts.student_misses import TRACE, decisions, reason, route

OUT = result_folder(4) / "misses.json"


def outcome(word, rule, events, trace, times):
    if not word["accepted"] and word["matched"]:
        at = word["t"]
        assert at % 20 == 0 and 20 <= at <= 20 * len(times)
        return (
            "late"
            if start_ms(at, float(times[at // 20 - 1]), rule["ms"], 10) > word["p"]
            else "short"
        )
    return reason(word, rule, events, trace)


def breakdown(data, rows):
    out = {}
    for kind in ("ordinary", "confusable"):
        alerts = Counter(
            c
            for event in data["clips"]
            if rows[event["clip"]]["kind"] == kind
            for c, _ in event["signals"]
        )
        out[kind] = [alerts[i] for i in range(1, 6)]
    hits = Counter(w["label"] for w in data["words"] if w["accepted"])
    out["accepted"] = [hits[i] for i in range(1, 6)]
    assert all(sum(v) == data["stats"][k] for k, v in out.items())
    return out


def losses(cfg, r, d, base, waits):
    f = result_folder(4) / r["file"]
    assert sha(f) == r["sha256"]
    data = read(f)
    signals = {row["clip"]: row["signals"] for row in data["clips"]}
    previous = None
    counts, missed, routes = Counter(), Counter(), defaultdict(Counter)
    for reference, w in same_words(base, data):
        i = w["clip"]
        if i != previous:
            pos = slice(d.off[i], d.off[i] + d.lens[i])
            x = d.m[pos]
            schedule = waits[pos]
            events = signals.get(i, [])
            assert batch_events(x, cfg) == events
            trace = decisions(x, cfg)
            previous = i
        cause = outcome(w, cfg, events, trace, schedule)
        counts[cause] += 1
        if reference["accepted"]:
            if r["ms"] == 500:
                routes[route(d.rows[i], reference)][cause] += 1
            if not w["accepted"]:
                missed[cause] += 1
    s = r["stats"]
    assert counts["timely"] == s["accepted"] and sum(counts.values()) == 938
    assert counts["late"] == s["matchedLate"] and counts["short"] == s["matchedShort"]
    assert sum(missed.values()) == r["change"]["lostPass"]
    if r["ms"] == 500:
        expected = read(TRACE / "staged-summary.json")["study"]["500"][
            "acceptedByRoute"
        ]
        assert {key: sum(item.values()) for key, item in routes.items()} == expected
    return {
        "tag": r["tag"],
        "ms": r["ms"],
        "counts": counts,
        "lost": missed,
        "routes": dict(routes),
        "reference": breakdown(base, d.rows),
        "student": breakdown(data, d.rows),
    }


def audit():
    doc = locked()
    file = result_folder(4) / "summary.json"
    selected = main_rows(read(file))
    baseline = {m: incumbent(m) for m in (100, 250, 500)}
    waits = np.load(COSTS, allow_pickle=False)
    results = []
    for name in sorted({r["tag"] for r in selected}, reverse=True):
        d = Playback("test", scores("test", name, 4), 20)
        for r in selected:
            if r["tag"] != name:
                continue
            c = next(
                ref
                for ref in doc["selected"]["per_depth"]
                if (ref["name"], ref["ms"], ref["tier"]) == (name, r["ms"], "primary")
            )
            row = losses(c, r, d, baseline[r["ms"]], waits)
            results.append(row)
            print(name, r["ms"], dict(row["counts"]), flush=True)
        del d
    assert len(results) == 12
    return {"selection": sha(lockfile()), "summary": sha(file), "rows": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = audit()
    if args.check:
        assert data == read(OUT)
    else:
        write(OUT, data)
