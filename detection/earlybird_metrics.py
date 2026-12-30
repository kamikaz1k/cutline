"""Measures shared between the continuous comparison and isolated podcast replays."""

import math
import statistics
from collections import Counter, defaultdict

import numpy as np

BUDGETS = (100, 250, 500)


def word_result(w, event, delay, end, recording, clip):
    """Grade only the first qualifying same-class alert, no credit for spillover."""
    a, b, first = w["a"], w["b"], w.get("first")
    if first is not None and not a < first < b:
        raise ValueError("First phone must end inside the target")
    limit = a if first is None else first
    left = right = heard = ready = wait = None
    if event is not None:
        assert event["label"] == w["label"] and a <= event["heard"] <= event["ready"]
        heard = event["heard"] - a
        ready = event["ready"] - a
        wait = event["ready"] - event["heard"]
        left = max(0, math.ceil((event["ready"] + 20 - delay) / 20) * 20)
        right = min(end, event["heard"] + 240)
    present = event is not None
    covers_end = present and right >= b
    full = covers_end and left <= a
    accepted = covers_end and left <= limit
    if not present:
        failure = "no_match"
    elif accepted:
        failure = "strict" if full else "first_only"
    elif left > limit:
        failure = "late_and_short" if right < b else "late"
    else:
        failure = "short"
    masked = max(0, min(b, right) - max(a, left)) if present else 0
    past_first = max(0, min(b, right) - max(limit, left)) if present else 0
    return {
        "recording": recording,
        "clip": clip,
        "word": w["word"],
        "label": w["label"],
        "start": a,
        "end": b,
        "first": first,
        "agrees": bool(w.get("agreement")),
        "matched": present,
        "heardMS": heard,
        "readyMS": ready,
        "waitMS": wait,
        "cutStart": left,
        "cutEnd": right,
        "guessed": bool(event and event.get("guessed")),
        "full": full,
        "accepted": accepted,
        "byStart": present and ready <= delay,
        "byFirst": present and ready <= delay + limit - a,
        "reachable": present and left <= limit,
        "reachableOnset": present and left <= a,
        "beforeEnd": present and ready < b - a,
        "minus40": covers_end and left <= (max(a + 1, first - 40) if first is not None else a),
        "plus40": covers_end and left <= (min(b - 1, first + 40) if first is not None else a),
        "audibleMS": b - a - masked,
        "beyondMS": b - limit - past_first,
        "result": failure,
    }


def distribution(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"p50": None, "p95": None}
    return {"p50": statistics.median(v), "p95": v[math.ceil(len(v) * 0.95) - 1]}


def summarize(rows, detail=True):
    fields = (
        "matched",
        "byStart",
        "byFirst",
        "beforeEnd",
        "reachableOnset",
        "reachable",
        "full",
        "accepted",
        "minus40",
        "plus40",
        "audibleMS",
        "beyondMS",
        "guessed",
    )
    x = {field: sum(r[field] for r in rows) for field in fields}
    x.update(
        targets=len(rows),
        aligned=sum(r["first"] is not None for r in rows),
        timeMS=sum(r["end"] - r["start"] for r in rows),
        outcomes=Counter(r["result"] for r in rows),
        **{k: distribution(r[k] for r in rows) for k in ("heardMS", "readyMS", "waitMS")},
    )
    assert x["full"] <= x["minus40"] <= x["accepted"] <= x["plus40"]
    assert x["accepted"] <= x["reachable"] <= x["byFirst"] <= x["matched"]
    if detail:
        x["byWord"] = {
            word: summarize([r for r in rows if r["word"] == word], False)
            for word in sorted({r["word"] for r in rows})
        }
        x["initialF"] = summarize([r for r in rows if r["label"] == 1], False)
        x["agreed"] = summarize([r for r in rows if r["agrees"]], False)
    return x


def differences(early, nemo, draws=5000):
    """Resample paired recordings. A positive coverage gap favors Earlybird."""
    fields = ("byStart", "full", "accepted", "reachable")
    groups = defaultdict(list)
    shared = []
    both = Counter()
    for x, y in zip(early, nemo, strict=True):
        assert all(x[f] == y[f] for f in ("recording", "clip", "word", "start", "end", "first"))
        groups[x["recording"]].append([int(x[f]) - int(y[f]) for f in fields] + [1])
        both.update(f for f in fields if x[f] and y[f])
        if x["matched"] and y["matched"]:
            shared.append((x, y))
    rows = np.asarray([np.sum(v, axis=0) for v in groups.values()], dtype=np.int32)
    rng = np.random.default_rng(20261228)
    totals = []
    for start in range(0, draws, 100):
        n = min(draws - start, 100)
        totals.append(rows[rng.integers(0, len(rows), size=(n, len(rows)))].sum(axis=1))
    raw = np.vstack(totals)
    quantiles = np.percentile(100 * raw[:, :-1] / raw[:, -1:], [2.5, 97.5], axis=0)
    output = {}
    for j, f in enumerate(fields):
        a = sum(r[f] for r in early) - both[f]
        b = sum(r[f] for r in nemo) - both[f]
        output[f] = {
            "both": both[f],
            "onlyEarlybird": a,
            "onlyNemotron": b,
            "neither": len(early) - both[f] - a - b,
            "n": len(early),
            "recordings": len(groups),
            "gapPoints": round(100 * (a - b) / len(early), 2),
            "paired95Points": np.round(quantiles[:, j], 2).tolist(),
        }
    # Compare actual within-word timing differences. Subtracting medians of
    # different sets of recognized words does not yield this quantity.
    output["common"] = {"targets": len(shared)}
    for key in ("heardMS", "readyMS", "waitMS"):
        delta = [x[key] - y[key] for x, y in shared]
        output["common"][key] = {
            "earlybird": distribution(x[key] for x, _ in shared),
            "nemotron": distribution(y[key] for _, y in shared),
            "earlybirdMinusNemotron": distribution(delta),
            "lessEarlybird": sum(t < 0 for t in delta),
            "equal": delta.count(0),
            "lessNemotron": sum(t > 0 for t in delta),
        }
    return output


def targets(rows, links, events, charges, delay, fixed=None):
    """Grade the first same-class event for each isolated occurrence."""
    from .phone_alignment import agrees
    from .score import pair

    items = []
    for r in rows:
        if not r["times"]:
            continue
        key = r["id"]
        mapping = pair(r, events[key])
        for i, (word, label, span, marks) in enumerate(
            zip(r["words"], r["labels"], r["times"], links[key], strict=True)
        ):
            w = {
                "word": word,
                "label": label,
                "a": span[0],
                "b": span[1],
                "first": marks[0],
                "agreement": agrees(span, *marks),
            }
            event = None
            if i in mapping:
                tick = mapping[i]
                wait = charges[key][tick] if fixed is None else fixed
                event = {"label": label, "heard": tick, "ready": tick + wait}
            item = word_result(w, event, delay, r["samples"] / 16, r["recording"], key)
            items.append(item)
    return items
