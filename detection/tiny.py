"""Student-only CPU streaming, with bounded causal history and no large model or torch."""

import json
from pathlib import Path

import numpy as np
from scipy.special import erf

from .acoustic import OnlineMel, STAGES
from .direct import digest
from .gate import Rule, Gate

FILES = {"student": "small-distilled", "labels": "small-labels"}


def load_tiny(mode):
    name = FILES[mode.removesuffix("strict")]
    path = Path("models/detection") / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["numpy"] != digest(path):
        raise ValueError("Student deployment changed")
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    return weights, Rule(**meta["strict" if mode.endswith("strict") else "rule"])


def gelu(x):
    return (x * 0.5) * (1 + erf(x * 0.7071067811865476))


class IncrementalSmall:
    def __init__(self, weights):
        self.params = weights
        self.history = {}
        for i, (width, dilations) in enumerate(STAGES):
            for j, d in enumerate(dilations):
                self.history[(i, j)] = np.zeros((2 * d, width), np.float32)

    def linear(self, key, x):
        return x @ self.params[key + ".weight"].T + self.params[key + ".bias"]

    def norm(self, key, x):
        z = x - np.mean(x, axis=-1, keepdims=True)
        y = z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + 1e-5)
        return y * self.params[key + ".weight"] + self.params[key + ".bias"]

    def step(self, x):
        z = (x.astype(np.float32) - self.params["mean"]) * self.params["inv"]
        for i, (_, dilations) in enumerate(STAGES):
            stage = f"stages.{i}."
            z = gelu(self.linear(stage + "proj", z.reshape(len(z) // 2, -1)))
            for j, d in enumerate(dilations):
                name = stage + f"blocks.{j}."
                y = self.norm(name + "norm", z)
                history = np.concatenate((self.history[(i, j)], y))
                self.history[(i, j)] = history[-2 * d :].copy()
                window = np.concatenate((history[: -2 * d], history[d:-d], y), axis=1)
                z = z + self.linear(name + "finish", gelu(self.linear(name + "mix", window)))
            z = self.norm(stage + "norm", z)
        logits = self.linear("classifier", z).reshape(3, 6)
        return logits[:, 1:] - logits[:, :1]


class SmallDetector:
    def __init__(self, settings):
        weights, rule = settings
        self.mel = OnlineMel()
        self.net = IncrementalSmall(weights)
        self.gate = Gate(rule)

    def step(self, x):
        alert = self.gate.push(self.net.step(self.mel.step(x)))
        self.gate.alerts.clear()
        return [alert] if alert else []
