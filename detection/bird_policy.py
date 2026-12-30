"""Causal gate, matched-false-alert calibration and first-phoneme development grading."""

import math
from collections import Counter, defaultdict

import numpy as np


def combine(margins, rule, prior=None):
    """margins is [ticks, heads, classes]. prior is the PREVIOUS tick's combined evidence."""
    s = margins
    base = s[:, 2]
    if rule["kind"] == "later":
        signal = np.maximum(base, s[:, 3] + rule["recovery"])
    else:
        early = 0.68 * s[:, 0] + 0.32 * s[:, 6]
        middle = np.maximum(0.75 * s[:, 1] + 0.25 * s[:, 7], 0.64 * s[:, 7] + 0.36 * base)
        signal = np.maximum(
            np.maximum(early + rule["early"], middle + rule["mid"]),
            np.maximum(base, s[:, 3] + rule["recovery"]),
        )
    a = rule["smoothing"]
    return signal if prior is None or not a else (1 - a) * signal + a * prior


def values(scores, offsets, rule):
    signal = combine(scores, rule)
    a = rule["smoothing"]
    if a:
        y = (1 - a) * signal[1:] + a * signal[:-1]
        initial = signal[offsets].copy()
        signal[1:] = y
        signal[offsets] = initial
    best = np.argmax(signal, axis=1)
    return signal[np.arange(len(signal)), best], best + 1


def suppress(idx, labels, owners, offsets, hop=80, phase=20, cooldown=720):
    """Same-class cooldown per recording. Caller supplies ordered frame indices."""
    out = defaultdict(list)
    next_allowed = {}
    for j, owner, c in zip(idx, owners[idx], labels[idx], strict=True):
        clip = int(owner)
        t = int(j - offsets[owner]) * hop + phase
        if t >= next_allowed.get((clip, c), 0):
            next_allowed[clip, c] = t + cooldown
            out[clip].append([int(c), t])
    return out


def cutoff(scores, labels, mask, owners, offsets, limit, hop=80):
    """The lowest score boundary that stays within the clean event budget."""
    ordinary = np.flatnonzero(mask)
    v = scores[ordinary]
    assert np.all(np.isfinite(v)) and len(v) > limit
    k = min(limit * 16 + 32, len(v))
    while True:
        best = np.sort(np.argpartition(-v, k - 1)[:k])
        candidates = np.unique(v[best])

        def alarms(th, best=best):
            idx = ordinary[best[v[best] >= th]]
            return sum(len(a) for a in suppress(idx, labels, owners, offsets, hop).values())

        if alarms(candidates[0]) > limit or k == len(v):
            break
        k = min(4 * k, len(v))
    lo, hi = -1, len(candidates)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if alarms(candidates[mid]) <= limit:
            hi = mid
        else:
            lo = mid
    if hi == len(candidates):
        return float(np.nextafter(candidates[-1], np.float32(np.inf)))
    if lo < 0:
        return float(candidates[0])
    # Split the gap to limit sensitivity to single-stream arithmetic roundoff.
    return max(
        float(np.nextafter(candidates[lo], candidates[hi])),
        (float(candidates[lo]) + float(candidates[hi])) * 0.5,
    )


def grid(kind="joint", broad=False):
    triples = (
        [(-2, -1, -1), (-1, 0, -1), (0, 1, 0), (1, 1, 0), (0.5, 0.5, -0.5)]
        if kind != "later"
        else [(0, 0, -1), (0, 0, 0)]
    )
    if broad and kind != "later":
        triples += [(a, b, c) for a in [-2, 0, 1.5] for b in [-1.5, 0, 1.5] for c in [-3, 0, 1.5]]
    for early, mid, late in dict.fromkeys(triples):
        for smooth in [0, 0.22, 0.38] if broad else [0.23]:
            yield {"kind": kind, "early": early, "mid": mid, "recovery": late, "smoothing": smooth}


class Development:
    def __init__(self, data, hop=80, phase=20):
        from .bird_data import phones

        assert data.split == "dev"
        self.rows = data.rows
        self.offsets = data.offsets
        self.hop = hop
        self.phase = phase
        self.owners = np.repeat(np.arange(len(data.rows), dtype=np.int32), data.lens)
        self.clean = np.asarray([r["kind"] == "ordinary" for r in self.rows])[self.owners]
        self.hours = sum(r["samples"] for r in self.rows if r["kind"] == "ordinary") / 57600000
        marks = phones("dev", self.rows)
        self.words = {}
        for i, r in enumerate(self.rows):
            if r["times"]:
                self.words[i] = [
                    (a, b, c, t)
                    for (a, b), c, t in zip(r["times"], r["labels"], marks[r["id"]], strict=True)
                ]

    def grade(self, events, cost=8, hold=240):
        from .bird_data import BUDGETS
        from .score import pair

        counts = Counter()
        for i, items in events.items():
            k = self.rows[i]["kind"]
            counts[k] += len(items)
        counts["missedMS"] = 0
        for i, refs in self.words.items():
            matched = pair(self.rows[i], events.get(i, []))
            counts["matched"] += len(matched)
            stop = self.rows[i]["samples"] / 16
            for j, (a, b, c, first) in enumerate(refs):
                counts["n"] += 1
                if j not in matched:
                    counts["missedMS"] += b - a
                    continue
                t = matched[j]
                limit = first if first is not None else a
                end = min(t + hold, stop)
                for budget in BUDGETS:
                    left = max(0, math.ceil((t + cost + 20 - budget) / 20) * 20)
                    counts[str(budget)] += int(left <= limit and end >= b)
                    counts["strict" + str(budget)] += int(left <= a and end >= b)
                    if budget == 250:
                        counts["missedMS"] += b - a - max(0, min(b, end) - max(a, left))
                        counts["short"] += int(left <= limit and end < b)
        for key in ("ordinary", "confusable", "100", "250", "500", "short"):
            counts[key] += 0
        out = dict(counts)
        out["fp"] = counts["ordinary"] / self.hours
        return out

    def events(self, pred, rule):
        confidence, labels = values(pred, self.offsets, rule)
        return suppress(
            np.flatnonzero(confidence >= rule["threshold"]),
            labels,
            self.owners,
            self.offsets,
            self.hop,
            self.phase,
        )

    def select(self, pred, kind="joint", broad=False, limits=(20,), near_limit=None, notify=None):
        records = []
        if near_limit is not None:
            near = np.asarray([r["kind"] == "confusable" for r in self.rows])[self.owners]
        rules = list(grid(kind, broad))
        for idx, rule in enumerate(rules, 1):
            confidence, labels = values(pred, self.offsets, rule)
            for limit in limits:
                threshold = cutoff(
                    confidence, labels, self.clean, self.owners, self.offsets, limit, self.hop
                )
                if near_limit is not None:
                    threshold = max(
                        threshold,
                        cutoff(
                            confidence,
                            labels,
                            near,
                            self.owners,
                            self.offsets,
                            near_limit,
                            self.hop,
                        ),
                    )
                events = suppress(
                    np.flatnonzero(confidence >= threshold),
                    labels,
                    self.owners,
                    self.offsets,
                    self.hop,
                    self.phase,
                )
                m = self.grade(events)
                assert m["ordinary"] <= limit
                assert near_limit is None or m["confusable"] <= near_limit
                records.append(
                    {
                        "rule": dict(rule, threshold=threshold),
                        "limit": limit,
                        "metrics": m,
                        "score": rank(m),
                    }
                )
            if notify is not None:
                notify(idx, len(rules))
        return records


def rank(m):
    return (
        m["250"]
        + 0.46 * m["500"]
        + 0.18 * m["100"]
        - 0.55 * m["confusable"]
        + 0.04 * m["matched"]
        - 0.00045 * m["missedMS"]
    )


class LiveGate:
    """Use a single previous score vector plus independent class cooldowns."""

    def __init__(self, rule):
        self.rule = rule
        self.prior = None
        self.next = [0] * 6

    def push(self, s, tick):
        y = combine(s[None, :, :], self.rule)[0]
        a = self.rule["smoothing"]
        result = y if self.prior is None or not a else (1 - a) * y + a * self.prior
        self.prior = y
        c = int(np.argmax(result)) + 1
        if result[c - 1] >= self.rule["threshold"] and tick >= self.next[c]:
            self.next[c] = tick + 720
            return [c, tick]
        return None
