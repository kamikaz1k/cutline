"""Causal second check aligned to an earlier onset hypothesis. No decoder needed."""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .direct import Incremental, digest
from .gate import Merge


@dataclass(frozen=True)
class StagedRule:
    threshold: float
    lag: int = 3
    second: float = 0.5
    boost: float = 1.0
    cooldown: int = 9
    spelling_delay: int = 1200

    def __post_init__(self):
        if (
            not np.isfinite(self.threshold)
            or self.lag not in (2, 3)
            or not 0 < self.second < 1
            or not np.isfinite(self.boost)
            or self.cooldown < 1
            or self.spelling_delay < 0
        ):
            raise ValueError("Invalid staged rule")


def load_rule(path=Path("models/detection/early-staged.json")):
    item = json.loads(path.read_text())
    if item["base"] != digest(path.with_name("early-head.json")):
        raise ValueError("Staged settings do not match the detector")
    return StagedRule(**item["rule"])


def smooth(current, previous):
    return np.float32(0.7) * current + np.float32(0.3) * previous


def combine(first, second, earlier, rule):
    joint = (
        np.float32(rule.second) * second
        + np.float32(1 - rule.second) * earlier
        + np.float32(rule.boost)
    )
    return np.maximum(first, joint)


class StagedGate:
    """A second vote over the same word, never applied before its input has arrived."""

    def __init__(self, rule):
        self.rule = rule
        self.previous = np.full((2, 5), -np.inf, np.float32)
        self.early = deque([self.previous[0]] * rule.lag, maxlen=rule.lag)
        self.next = np.zeros(5, np.int64)
        self.frame = 0
        self.alerts = []

    def push(self, margin):
        x = margin[:2]
        if x.shape != (2, 5):
            raise ValueError("Expected two 5-class horizons")
        now = smooth(x, self.previous)
        self.previous = x.copy()
        values = combine(now[0], now[1], self.early[0], self.rule)
        self.early.append(now[0])
        c = int(values.argmax())
        t = self.frame
        self.frame += 1
        if values[c] >= self.rule.threshold and t >= self.next[c]:
            self.next[c] = t + self.rule.cooldown
            self.alerts.append([c + 1, t * 80 + 20])
            return self.alerts[-1]


class Backstop:
    """A spelling can cover a missed target, but it often repeats a recent direct alert."""

    def __init__(self, rule):
        self.spacing = Merge(cooldown_ms=rule.cooldown * 80)
        self.quiet = rule.spelling_delay
        self.blocked = {}

    def push(self, event, *, text):
        c, now = event
        if text and self.blocked.get(c, 0) > now:
            return None
        if self.spacing.push(event):
            if not text:
                self.blocked[c] = now + self.quiet
            return event

    def step(self, acoustic, spelling):
        return [
            e
            for events, text in ((acoustic, False), (spelling, True))
            for e in events
            if self.push(e, text=text)
        ]


class StagedSignals:
    def __init__(self, settings, mode, rule):
        self.head = Incremental(settings[0])
        self.gate = StagedGate(rule)
        self.join = Backstop(rule) if mode == "stagedtext" else None

    def push(self, frame, spelling=()):
        event = self.gate.push(self.head.step(frame))
        self.gate.alerts.clear()
        events = [] if event is None else [event]
        return events if self.join is None else self.join.step(events, spelling)


def frame_scores(margin, offsets, rule):
    x = margin[:, :2]
    values = smooth(x, np.roll(x, 1, axis=0))
    values[offsets] = -np.inf
    delayed = np.roll(values[:, 0], rule.lag, axis=0)
    # Mask only the leading part of each recording, even for very short clips.
    positions = np.arange(len(x))
    frames = positions - offsets[np.searchsorted(offsets, positions, side="right") - 1]
    delayed[frames < rule.lag + 1] = -np.inf
    scores = combine(values[:, 0], values[:, 1], delayed, rule)
    return scores.max(1), scores.argmax(1)


def join(acoustic, spelling, rule):
    if acoustic.keys() != spelling.keys():
        raise ValueError("Different recordings")
    out = {}
    for k, events in acoustic.items():
        merge = Backstop(rule)
        tagged = [(e, False) for e in events] + [(e, True) for e in spelling[k]]
        out[k] = [e for e, t in sorted(tagged, key=lambda p: p[0][1]) if merge.push(e, text=t)]
    return out
