"""Describe fixed decisions. No alternative rules or thresholds are evaluated."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from detection.cadence.policy import COOLDOWN
from detection.cadence.realtime import batch_events
from detection.nemotune.policy import combine, views
from detection.nemotune.precision import start_ms
from detection.recovery.decision import reduce_scores, smooth
from detection.recovery.evaluate import same_words
from detection.recovery.observations import clocks, inputs
from detection.student.evaluate import RESULTS, incumbent, locked
from detection.student.predict import LOCK, scores
from detection.student.shared import digest, read, write

TRACE = Path("artifacts/podcasts/checks")
OUT = RESULTS / "miss-audit.json"


def decisions(raw, rule):
    values = smooth(
        combine(raw, views(raw), rule["mode"]), np.array([0]), rule["smooth"]
    )
    values[:, 1] -= rule["penalty"]
    strength, winner = reduce_scores(values)
    times = 20 * np.arange(1, len(raw) + 1)
    return values, strength, winner, times


def reason(word, rule, events, trace):
    """Partition a failure using the original one-to-one matching window."""
    if word["accepted"]:
        return "timely"
    if word["matched"]:
        return (
            "late" if start_ms(word["t"], 8.0, rule["ms"], 10) > word["p"] else "short"
        )
    label, a, stop = word["label"], word["a"], word["b"] + 1000
    actual = [t for c, t in events if c == label]
    if any(a <= t <= stop for t in actual):
        return "assigned"
    values, strength, winner, times = trace
    window = (times >= a) & (times <= stop)
    crossing = times[window & (strength >= rule["threshold"]) & (winner == label)]
    if len(crossing):
        assert all(any(t <= i < t + COOLDOWN for t in actual) for i in crossing)
        return "cooldown"
    if (values[window, label - 1] >= rule["threshold"]).any():
        return "outscored"
    return "below"


def route(row, word):
    info = read(TRACE / "staged-paths" / f"{word['clip']:05d}.json")
    assert info["inputs"]["source"] == row["sha256"]
    assert info["inputs"]["rule"] == digest(Path("models/detection/early-staged.json"))
    assert info["inputs"]["weights"] == digest(Path("models/detection/encoder-4.json"))
    (origin,) = (
        name for c, t, name in info["paths"] if (c, t) == (word["label"], word["t"])
    )
    assert origin in ("direct", "recheck")
    return origin


def audit(ms, rule, record, rows):
    assert rule["name"] == record["tag"] and record["focus"] and rule["hop"] == 20
    path = RESULTS / record["file"]
    assert digest(path) == record["sha256"]
    student = read(path)
    assert student["stats"] == record["stats"]
    baseline = incumbent(ms)
    alerts = {c["clip"]: c["signals"] for c in student["clips"]}
    values = scores("test", rule["name"])
    lens, off = clocks(rows)
    counts, missed, routes = Counter(), Counter(), defaultdict(Counter)
    previous = None
    for ref, word in same_words(baseline, student):
        clip = word["clip"]
        if previous != clip:
            raw = values[4 * off[clip] : 4 * (off[clip] + lens[clip])]
            events = alerts.get(clip, [])
            assert events == batch_events(raw, rule)
            trace = decisions(raw, rule)
            previous = clip
        failure = reason(word, rule, events, trace)
        counts[failure] += 1
        if ref["accepted"]:
            if ms == 500:
                routes[route(rows[clip], ref)][failure] += 1
            if not word["accepted"]:
                missed[failure] += 1
    s = student["stats"]
    assert counts["timely"] == s["accepted"] and sum(counts.values()) == s["n"]
    assert counts["late"] == s["matchedLate"] and counts["short"] == s["matchedShort"]
    assert sum(missed.values()) == record["change"]["lostPass"]
    if ms == 500:
        known = read(TRACE / "staged-summary.json")["study"]["500"]["acceptedByRoute"]
        assert {k: sum(v.values()) for k, v in routes.items()} == known
    return {"counts": counts, "missedLeader": missed, "teacherRoutes": routes}


def main(check=False):
    selection = locked()
    summary = read(RESULTS / "summary.json")
    assert summary["selection"] == digest(LOCK)
    rows = inputs("test")
    data = {
        "source": digest(RESULTS / "summary.json"),
        "program": digest(Path(__file__)),
    }
    for key, rule in selection["primary"].items():
        (record,) = (
            r for r in summary["results"] if r["ms"] == int(key) and r["focus"]
        )
        data[key] = audit(int(key), rule, record, rows)
        print(key, data[key], flush=True)
    if check:
        assert data == read(OUT)
    else:
        write(OUT, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(**vars(parser.parse_args()))
