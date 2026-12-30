"""Frame-by-frame causal gates and development-only sensitivity calibration."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    threshold: float
    hits: int
    late_discount: float
    cooldown: int = 9
    frame_ms: int = 80
    first_ms: int = 20

    def __post_init__(self):
        if self.hits not in (1, 2) or self.cooldown < 1 or not np.isfinite(self.threshold):
            raise ValueError("Invalid detection rule")


@dataclass(frozen=True)
class WeightedRule(Rule):
    current: float = 0.7

    def __post_init__(self):
        super().__post_init__()
        if not (0 < self.current < 1) or self.hits != 2:
            raise ValueError("Invalid frame weights")


class Gate:
    def __init__(self, rule):
        self.rule = rule
        self.previous = np.full(5, -np.inf, dtype=np.float32)
        self.next = np.zeros(5, dtype=int)
        self.frame = 0
        self.alerts = []

    def push(self, margin):
        m = pool(margin, self.rule.late_discount)
        values = np.minimum(self.previous, m) if self.rule.hits == 2 else m
        if isinstance(self.rule, WeightedRule):
            values = m * np.float32(self.rule.current) + self.previous * np.float32(
                1 - self.rule.current
            )
        self.previous = m
        category = int(np.argmax(values))
        f = self.frame
        self.frame += 1
        if values[category] >= self.rule.threshold and f >= self.next[category]:
            self.next[category] = f + self.rule.cooldown
            self.alerts.append([category + 1, self.rule.first_ms + f * self.rule.frame_ms])
            return self.alerts[-1]


def pool(margin, discount):
    """Early horizon competes with two later, potentially more accurate horizons."""
    if margin.shape[-2:] != (3, 5):
        raise ValueError("Expected three 5-class horizons")
    late = np.maximum(margin[..., 1, :], margin[..., 2, :])
    return np.maximum(margin[..., 0, :], late - np.float32(discount))


def frame_scores(margin, offsets, discount, hits, current=None):
    v = pool(margin, discount)
    if hits == 2:
        earlier = np.roll(v, 1, axis=0)
        v = (
            np.minimum(v, earlier)
            if current is None
            else v * np.float32(current) + earlier * np.float32(1 - current)
        )
        v[offsets] = -np.inf
    elif hits != 1:
        raise ValueError("Unsupported hit count")
    return v.max(axis=1), v.argmax(axis=1)


def sparse(scores, classes, offsets, rule, indices=None):
    """Vectorized, time-ordered equivalent to Gate, resetting per clip."""
    if indices is None:
        indices = np.flatnonzero(scores >= rule.threshold)
    owner = np.searchsorted(offsets, indices, side="right") - 1
    last = {}
    alerts = defaultdict(list)
    for i, j in zip(indices, owner):
        c = int(classes[i]) + 1
        f = int(i - offsets[j])
        if f < last.get((j, c), 0):
            continue
        last[j, c] = f + rule.cooldown
        alerts[int(j)].append([c, rule.first_ms + rule.frame_ms * f])
    return alerts


def threshold(scores, cls, offsets, controls, budget, hits, discount):
    """Lowest threshold within the specified number of development false alarms."""
    locations = np.flatnonzero(controls & np.isfinite(scores))
    if len(locations) <= budget:
        raise ValueError("Too few control frames")
    top = min(len(locations), max(512, 16 * (budget + 1)))
    while True:
        x = scores[locations]
        keep = locations[np.argpartition(x, -top)[-top:]]
        low = float(np.min(scores[keep]))
        # Include all ties at the boundary. With a fixed refractory period,
        # the number of selected events is monotone as more frames qualify.
        keep = locations[x >= low]
        values = np.unique(scores[keep])

        def count(t):
            rule = Rule(float(t), hits, discount)
            subset = keep[scores[keep] >= t]
            return sum(map(len, sparse(scores, cls, offsets, rule, subset).values()))

        if count(values[0]) > budget or top == len(locations):
            break
        top = min(len(locations), top * 2)
    left, right = 0, len(values)
    while left < right:
        mid = (left + right) // 2
        if count(values[mid]) > budget:
            left = mid + 1
        else:
            right = mid
    # Exactly equal logits belong to one side of the decision.
    if left == 0:
        return float(values[0])
    return float(np.nextafter(values[left - 1], np.float32(np.inf)))


def outputs(data, scores, categories, rule):
    hits = sparse(scores, categories, data.offsets, rule)
    return {r["id"]: hits.get(j, []) for j, r in enumerate(data.rows)}


def apply(data, margin, rule):
    scores, cls = frame_scores(
        margin, data.offsets, rule.late_discount, rule.hits, getattr(rule, "current", None)
    )
    return outputs(data, scores, cls, rule)


def calibration(data, margin, limits=(6, 1), reserve=40):
    from .score import measure

    if any(r["split"] != "dev" for r in data.rows):
        raise ValueError("Calibration is limited to development")
    controls = np.repeat([r["kind"] == "ordinary" for r in data.rows], data.lengths)
    hours = sum(r["samples"] for r in data.rows if r["kind"] == "ordinary") / 57600000
    for hits in (1, 2):
        for discount in (0.0, 3.0, 7.0, 50.0):
            scores, cls = frame_scores(margin, data.offsets, discount, hits)
            for limit in limits:
                cut = threshold(
                    scores, cls, data.offsets, controls, int(limit * hours), hits, discount
                )
                rule = Rule(cut, hits, discount)
                pred = outputs(data, scores, cls, rule)
                result = measure(data.rows, pred, reserve=reserve, detail=False)
                if result["clean_rate"] > limit + 1e-8:
                    raise ValueError("Calibration exceeded false-alarm limit")
                yield limit, rule, result


def rank(metrics):
    return (metrics["by500"], metrics["hits"], -metrics["clean_rate"], -metrics["near_rate"])


class Merge:
    """Allow a second source to recover misses without retracting earlier signals."""

    def __init__(self, cooldown_ms=720):
        self.cooldown_ms = cooldown_ms
        self.ready = {}
        self.last_ms = -1

    def push(self, event):
        category, now = event
        if now < self.last_ms:
            raise ValueError("Alerts must arrive in order")
        self.last_ms = now
        if now >= self.ready.get(category, 0):
            self.ready[category] = now + self.cooldown_ms
            return event


def merge(first, second):
    if first.keys() != second.keys():
        raise ValueError("Different source recordings")
    out = {}
    for key, events in first.items():
        gate = Merge()
        chronological = sorted(events + second[key], key=lambda e: e[1])
        out[key] = [e for e in chronological if gate.push(e)]
    return out
