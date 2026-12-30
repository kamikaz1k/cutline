"""Counterfactual endpoint edits on identical alerts. Original fixed comparison stays intact."""

import math
from collections import Counter

import numpy as np

from .bird_data import BUDGETS, PILOT, ROOT, read
from .earlybird_corpus import write
from .score import pair


def active_trace(events, preds, hop=80, phase=20, waits=None):
    """Record only the subsequent same-class active-word evidence, without labels."""
    out = {}
    for c, t in events:
        j = (t - phase) // hop
        assert j * hop + phase == t and j >= 0
        out[t] = [
            [i * hop + phase, float(preds[i, 5, c - 1]), None if waits is None else float(waits[i])]
            for i in range(j + 1, min(len(preds), j + 1 + 400 // hop))
        ]
    return out


def reach(t, delay, wait):
    return max(0, math.ceil((t + wait + 20 - delay) / 20) * 20)


def endpoint(t, delay, cost, future, rule):
    """At each update, extend only while the existing edit can still be joined."""
    if isinstance(rule, int):
        return t + rule
    last = t + 240
    for clock, confidence, measured in future:
        if reach(clock, delay, cost if measured is None else measured) > last:
            break
        if confidence >= rule["threshold"]:
            last = max(last, clock + rule["padding"])
    return last


def merged(segments):
    out = []
    for a, b in sorted(segments):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def exposure(a, b, first, cuts):
    """What a listener hears after all cuts, including those caused by nearby alerts."""
    assert a <= first < b
    muted = sum(max(0, min(y, b) - max(x, a)) for x, y in cuts)
    tail = sum(max(0, min(y, b) - max(x, first)) for x, y in cuts)
    assert 0 <= tail <= b - first and 0 <= muted <= b - a
    return {
        "playFull": int(muted == b - a),
        "playAllowed": int(tail == b - first),
        "playOpen": int(muted == 0),
        "playAudibleMS": b - a - muted,
        "playBeyondMS": b - first - tail,
        "playTailMS": b - first,
    }


def grade(rows, phones, events, evidence, rule, cost=8, times=None):
    """Per-match timing plus union-of-edits side effects on every clip including controls."""
    totals = {
        ms: Counter(n=0, accepted=0, full=0, missed=0, ordinary=0, confusable=0, extra=0, touched=0)
        for ms in BUDGETS
    }
    for i, r in enumerate(rows):
        signals = events.get(i, [])
        items = [
            (a, b, p if p is not None else a)
            for (a, b), p in zip(r["times"], phones.get(r["id"], []), strict=True)
        ]
        if not signals and not items:
            continue
        matched = pair(r, signals)
        target = merged(r["times"])
        for ms, d in totals.items():
            spans = {}
            for _, t in signals:
                wait = cost if times is None else times[i][t]
                a = reach(t, ms, wait)
                b = min(
                    r["samples"] / 16, endpoint(t, ms, cost, evidence.get(i, {}).get(t, []), rule)
                )
                spans[t] = (a, b)
            cuts = merged(spans.values())
            total = sum(b - a for a, b in cuts)
            if r["kind"] in ("ordinary", "confusable"):
                d[r["kind"]] += total
            elif items:
                overlap = sum(max(0, min(b, v) - max(a, u)) for a, b in cuts for u, v in target)
                d["extra"] += total - overlap
            d["touched"] += bool(cuts)
            for k, (a, b, p) in enumerate(items):
                d["n"] += 1
                left, right = spans.get(matched.get(k), (0, 0))
                d["accepted"] += int(left <= p and right >= b)
                d["full"] += int(left <= a and right >= b)
                d["missed"] += b - a - max(0, min(b, right) - max(a, left))
                if times is not None:
                    d["matchingBeyondMS"] += b - p - max(0, min(b, right) - max(p, left))
                    d.update(exposure(a, b, p, cuts))
    return totals


def dev_study(dev, data, events, scores, standard, folder):
    from .bird_data import phones

    marks = phones("dev", data.rows)
    evidence = {
        i: active_trace(es, scores[data.offsets[i] : data.offsets[i] + data.lens[i]], dev.hop)
        for i, es in events.items()
    }
    rules = [240, 400] + [
        {"threshold": c, "padding": p} for c in [-5, -3, -1, 1, 3] for p in [80, 160, 240]
    ]
    results = [
        {"rule": rule, "counts": grade(data.rows, marks, events, evidence, rule)} for rule in rules
    ]
    # A first check against the independent development scorer.
    base = results[0]["counts"]
    assert all(base[ms]["accepted"] == standard[str(ms)] for ms in BUDGETS)
    assert standard["missedMS"] == base[250]["missed"]

    # No more than 5% extra control removal and an average of at most 20 ms extra per target.
    def valid(x):
        d = x["counts"][250]
        b = base[250]
        return d["extra"] <= b["extra"] + 20 * d["n"] and all(
            d[k] <= b[k] * 1.05 for k in ["ordinary", "confusable"]
        )

    def key(x):
        d = x["counts"]
        return (
            d[250]["accepted"] + 0.46 * d[500]["accepted"] + 0.18 * d[100]["accepted"],
            -d[250]["extra"],
        )

    selected = max([x for x in results if valid(x)], key=key)
    baseline = {z["id"]: z["early"] for z in read(ROOT / "stagedtext-dev.json")}
    nemotron = {i: baseline[r["id"]] for i, r in enumerate(data.rows)}
    other = {hold: grade(data.rows, marks, nemotron, {}, hold) for hold in [240, 400]}
    result = {"base": results[0], "selected": selected, "grid": results, "nemotron": other}
    write(folder / "endings.json", result)
    print("Endpoint", selected["rule"], "250 ms", dict(selected["counts"][250]), flush=True)
    return result


if __name__ == "__main__":
    import sys

    from .bird_features import Features
    from .bird_policy import Development

    data = Features("dev", verify=False)
    dev = Development(data)
    for run in sys.argv[1:]:
        folder = PILOT / f"run-{int(run):02d}"
        info = read(folder / "selected.json")["20"]
        scores = np.load(folder / "dev.npy", mmap_mode="r", allow_pickle=False)
        events = dev.events(scores, info["rule"])
        dev_study(dev, data, events, scores, info["metrics"], folder)
