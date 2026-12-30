"""Development-only headroom for a verifier on weaker existing predictions.

No model selection or fitting. Only the individual word ceilings consult the
timing labels. They are deliberately optimistic and cannot be used as alerts.
"""

import math
from collections import Counter

import numpy as np

from .bird_data import BUDGETS, PILOT, ROOT, WEIGHTS, phones, read
from .bird_end import exposure, grade, merged, reach
from .bird_features import Features
from .bird_policy import Development, suppress, values
from .earlybird_corpus import digest, write

COST = 8
HOLD = 240
RATES = (10, 60, 600)
EXTRA = (5, 20, 40, 80)


def eligible(confidence, labels, offsets, lens, base, threshold):
    """Offer subthreshold ticks except during the primary same-class cooldown."""
    allowed = confidence < threshold
    for i, alerts in base.items():
        for c, tick in alerts:
            start = int(offsets[i]) + (tick - 20) // 80 + 1
            stop = min(start + 8, int(offsets[i] + lens[i]))
            allowed[start:stop] &= labels[start:stop] != c
    return allowed


def lower_bound(values, limit):
    """At most limit ordinary candidate frames. Do not split tied scores."""
    assert 0 < limit < len(values)
    top = np.partition(values, -limit - 1)
    edge = top[-limit]
    if edge == top[-limit - 1]:
        edge = np.nextafter(edge, np.float32(np.inf))
    assert int(np.count_nonzero(values >= edge)) <= limit
    return float(edge)


def prospects(items, original, candidates, ms):
    """How many untouched targets have at least one usable weaker prediction?"""
    cuts = merged((reach(t, ms, COST), t + HOLD) for _, t in original)
    out = Counter(n=0, possible=0, touch=0, strict=0)
    out.update({f"plus{extra}": 0 for extra in EXTRA})
    for a, b, c, first in items:
        opening = a if first is None else first
        if not exposure(a, b, opening, cuts)["playOpen"]:
            continue
        out["n"] += 1
        # Only for the ceiling. The imagined verifier can skip all bad proposals.
        ticks = [t for label, t in candidates if c == label and a <= t <= b + 1000]
        spans = [(reach(t, ms, COST), t + HOLD) for t in ticks]
        out["touch"] += int(any(l < b and r > a for l, r in spans))
        out["possible"] += int(any(l <= opening and r >= b for l, r in spans))
        out["strict"] += int(any(l <= a and r >= b for l, r in spans))
        for extra in EXTRA:
            out[f"plus{extra}"] += int(
                any(reach(t, ms, COST + extra) <= opening and t + HOLD >= b for t in ticks)
            )
    assert out["strict"] <= out["possible"] <= out["touch"] <= out["n"]
    curve = [out["possible"], *[out[f"plus{e}"] for e in EXTRA]]
    assert curve == sorted(curve, reverse=True)
    return out


def diagnostic():
    cfg = WEIGHTS / "detector.json"
    config = read(cfg)
    assert config == read(PILOT / "serial/detector.json") and config["hop"] == 80
    folder = PILOT / f"run-{config['run']:02d}"
    assert digest(folder / "dev.npy") == read(folder / "best.json")["dev"]
    cache = np.load(folder / "dev.npy", mmap_mode="r", allow_pickle=False)
    features = Features("dev", verify=False)
    assert all(phase == 20 for _, _, phase in features.meta)
    dev = Development(features)
    marks = phones("dev", dev.rows)
    rule = config["rule"]
    confidence, labels = values(cache, dev.offsets, rule)
    base = dev.events(cache, rule)
    assert dev.grade(base) == read(folder / "selected.json")["20"]["metrics"]
    weak = eligible(confidence, labels, dev.offsets, features.lens, base, rule["threshold"])
    near = np.asarray([r["kind"] == "confusable" for r in dev.rows])[dev.owners]
    ordinary = confidence[weak & dev.clean]

    def score(alerts):
        charges = {i: {t: COST for _, t in seq} for i, seq in alerts.items()}
        result = grade(dev.rows, marks, alerts, {}, HOLD, times=charges)
        return {
            "ordinary": sum(
                len(alerts.get(i, [])) for i, r in enumerate(dev.rows) if r["kind"] == "ordinary"
            ),
            "confusable": sum(
                len(alerts.get(i, [])) for i, r in enumerate(dev.rows) if r["kind"] == "confusable"
            ),
            "playback": result,
        }

    saved = {r["id"]: r["early"] for r in read(ROOT / "stagedtext-dev.json")}
    reference = score({i: saved[r["id"]] for i, r in enumerate(dev.rows)})
    primary = score(base)
    assert primary["playback"][250]["accepted"] == dev.grade(base)["250"]
    outputs = []
    for rate in (*RATES, None):
        threshold = lower_bound(ordinary, math.floor(dev.hours * rate)) if rate else None
        selected = weak if threshold is None else weak & (confidence >= threshold)
        stats = {ms: Counter() for ms in BUDGETS}
        for i, items in dev.words.items():
            start = int(dev.offsets[i])
            frames = np.flatnonzero(selected[start : start + features.lens[i]])
            proposals = [(int(labels[start + j]), int(j) * 80 + 20) for j in frames]
            for ms in BUDGETS:
                stats[ms].update(prospects(items, base.get(i, []), proposals, ms))
        for ms in BUDGETS:
            assert stats[ms]["n"] == primary["playback"][ms]["playOpen"]
        outcome = {
            "rate": rate,
            "threshold": threshold,
            "ordinaryProposals": int(np.count_nonzero(selected & dev.clean)),
            "similarProposals": int(np.count_nonzero(selected & near)),
            "totalProposals": int(np.count_nonzero(selected)),
            "ceiling": stats,
        }
        if rate:
            lower = suppress(
                np.flatnonzero(confidence >= threshold), labels, dev.owners, dev.offsets
            )
            outcome["lowerGate"] = score(lower)
        print(
            rate,
            outcome["ordinaryProposals"],
            outcome["similarProposals"],
            dict(stats[250]),
            dict(stats[500]),
            flush=True,
        )
        outputs.append(outcome)
    result = {
        "config": digest(cfg),
        "split": "dev",
        "costMS": COST,
        "ticks": len(confidence),
        "ordinaryHours": dev.hours,
        "primary": primary,
        "reference": reference,
        "results": outputs,
    }
    write(PILOT / "candidate-opportunities-dev.json", result)


if __name__ == "__main__":
    diagnostic()
