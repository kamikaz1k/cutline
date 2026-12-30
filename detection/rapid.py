"""Early sound-class decisions from the same 80 ms stream as the recovery detector."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .direct import Incremental, digest, load_head, quantize
from .gate import Gate, Merge, Rule, frame_scores
from .staged import Backstop, StagedSignals, load_rule

ROOT = Path("models/detection")
MODES = ("prefix", "onset", "quick", "rapid", "rapidtext")


@dataclass(frozen=True)
class QuickRule:
    threshold: float
    first: float
    previous: float
    hits: int = 0
    late_discount: float = 0.0

    def __post_init__(self):
        if (
            self.hits not in (0, 1, 2)
            or not 0 <= self.first <= 1
            or not 0 <= self.previous < 1
            or not np.isfinite(self.threshold)
        ):
            raise ValueError("Bad quick trigger")

    def standard(self):
        return Rule(self.threshold, self.hits or 1, self.late_discount)


def mix(margin, previous, rule):
    x = margin[..., 0, :] * np.float32(rule.first) + margin[..., 1, :] * np.float32(1 - rule.first)
    if rule.previous:
        x = x * np.float32(1 - rule.previous) + previous * np.float32(rule.previous)
    return x


def offline_scores(margin, offsets, rule):
    if rule.hits:
        return frame_scores(margin, offsets, rule.late_discount, rule.hits)
    values = mix(margin, np.roll(margin[:, 0], 1, axis=0), rule)
    if rule.previous:
        values[offsets] = -np.inf
    return values.max(1), values.argmax(1)


class QuickGate:
    def __init__(self, rule):
        self.rule = rule
        self.previous = np.full(5, -np.inf, np.float32)
        self.trigger = Gate(rule.standard())

    def push(self, x):
        if self.rule.hits:
            return fire(self.trigger, x)
        values = mix(x, self.previous, self.rule)
        self.previous = x[0].copy()
        return fire(self.trigger, np.broadcast_to(values, (3, 5)))


def fire(gate, x):
    event = gate.push(x)
    gate.alerts.clear()
    return [event] if event else []


def load_single(name, folder=ROOT):
    config = folder / (name + "-head.json")
    meta = json.loads(config.read_text())
    file = config.with_suffix(".npz")
    if meta["type"] != name or digest(file) != meta["numpy"]:
        raise ValueError("Incorrect early model")
    with np.load(file, allow_pickle=False) as z:
        params = dict(z)
    return params, meta


def settings(mode="all", folder=ROOT):
    if mode not in (*MODES, "all"):
        raise ValueError("Unknown timing option")
    out = {}
    if mode not in ("onset", "quick"):
        out["prefix"] = load_single("prefix", folder)
    if mode != "prefix":
        out["onset"] = load_single("onset", folder)
    if mode in ("rapid", "rapidtext", "all"):
        stage = folder / "early-staged.json"
        if any(data["recovery"] != digest(stage) for _, data in out.values()):
            raise ValueError("Incompatible recovery settings")
        out["stage"] = load_rule(stage)
        if mode != "all":
            out["base"] = load_head(folder / "early-head.json")
    return out


class EarlyGates:
    """All clocks count newly acquired speech, never retroactive model timestamps."""

    def __init__(self, params, mode="all"):
        self.mode = mode
        self.merge = mode in ("all", "rapid", "rapidtext")
        if "prefix" in params:
            weights, meta = params["prefix"]
            self.prefix = Incremental(weights)
            self.first = Gate(Rule(**meta["rules"]["6"]))
            self.strict = Gate(Rule(**meta["rules"]["1"]))
        if "onset" in params:
            weights, meta = params["onset"]
            self.onset = Incremental(weights)
            self.original = Gate(Rule(**meta["rules"]["6"]))
            self.quick = QuickGate(QuickRule(**meta["quick"]["2"]))
            self.normal = QuickGate(QuickRule(**meta["quick"]["3"]))
        if self.merge:
            self.spacing = Merge()
            self.spelling = Backstop(params["stage"])

    def step(self, x, staged=(), spelling=()):
        out = {}
        if self.mode not in ("onset", "quick"):
            p = self.prefix.step(x)
            if self.mode in ("all", "prefix"):
                out["prefix"] = fire(self.first, p)
        if self.mode != "prefix":
            y = self.onset.step(x)
            if self.mode in ("all", "onset"):
                out["onset"] = fire(self.original, y)
            if self.mode in ("all", "quick"):
                out["quick"] = self.quick.push(y)
        if self.merge:
            early = fire(self.strict, p) + self.normal.push(y)
            acoustic = [a for a in (*early, *staged) if self.spacing.push(a)]
            out["rapid"] = acoustic
            if self.mode != "rapid":
                out["rapidtext"] = self.spelling.step(acoustic, spelling)
        return out


class Detector:
    def __init__(self, net, dec, fast, params, mode):
        from .live import Stream

        self.mode = mode
        self.stream = Stream(net, dec if mode == "rapidtext" else None, 1, fast)
        self.early = EarlyGates(params, mode)
        self.stage = None
        if self.early.merge:
            self.stage = StagedSignals(params["base"], "staged", params["stage"])

    def step(self, block):
        taps = []
        self.stream.step(block, taps=taps)
        x = quantize(np.stack([np.asarray(v)[0, 0] for v in taps]))
        staged = self.stage.push(x) if self.stage is not None else []
        tracker = self.stream.tracker
        out = self.early.step(x, staged, tracker.early)
        tracker.early.clear()
        tracker.closed.clear()
        return out[self.mode]
