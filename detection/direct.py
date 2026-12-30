"""Small NumPy implementation of the trained causal head. Works without PyTorch."""

from collections import deque
import json
import math
import hashlib
from pathlib import Path

import numpy as np

from .gate import Rule, Gate, Merge, WeightedRule

USE_TEXT = ("combo", "assisted", "blendtext")


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_head(path=Path("models/detection/early-head.json")):
    record = json.loads(path.read_text())
    for presets in (path.with_name("early-presets.json"), path.with_name("early-smooth.json")):
        if not presets.is_file():
            continue
        config = json.loads(presets.read_text())
        if config["base"] != digest(path):
            raise ValueError("Presets are for another detector")
        record["rules"].update(config["rules"])
    weights = path.with_suffix(".npz")
    if digest(weights) != record["numpy"]:
        raise ValueError("Deployment weights have changed")
    with np.load(weights, allow_pickle=False) as archive:
        params = dict(archive)
    return params, {
        key: (WeightedRule if "current" in r else Rule)(**r) for key, r in record["rules"].items()
    }


def gelu(x):
    coeff = np.fromiter(map(math.erf, x * 0.7071067811865476), dtype=np.float32, count=x.size)
    return (x * 0.5) * (1 + coeff)


def quantize(layers):
    if layers.shape != (2, 1024):
        raise ValueError("Missing encoder states")
    h = layers.astype(np.float32)
    s = np.maximum(np.abs(h).max(-1, keepdims=True) / 127, 1e-6)
    q = np.rint(h / s)
    return (q * s.astype(np.float16).astype(np.float32)).reshape(-1)


class Incremental:
    def __init__(self, weights):
        self.params = weights
        width = len(weights["norm.bias"])
        self.cache = [deque([np.zeros(width, np.float32)] * (2 * d), maxlen=2 * d) for d in (1, 2)]

    def linear(self, key, x):
        return self.params[key + ".weight"] @ x + self.params[key + ".bias"]

    def norm(self, key, x):
        z = x - np.mean(x)
        y = z / np.sqrt(np.mean(z * z) + 1e-5)
        return y * self.params[key + ".weight"] + self.params[key + ".bias"]

    def step(self, frame):
        x = np.clip((frame - self.params["mean"]) * self.params["scale"], -6, 6)
        z = gelu(self.linear("project", x))
        for j, history in enumerate(self.cache):
            base = f"blocks.{j}."
            y = self.norm(base + "norm", z)
            u = np.concatenate((history[0], history[len(history) // 2], y))
            history.append(y)
            z = z + self.linear(base + "finish", gelu(self.linear(base + "mix", u)))
        logits = self.linear("out", self.norm("norm", z)).reshape(3, 6)
        return logits[:, 1:] - logits[:, :1]


class Signals:
    def __init__(self, settings, mode):
        params, rules = settings
        self.head = Incremental(params)
        self.gate = Gate(rules[mode])
        self.merger = Merge() if mode in USE_TEXT else None

    def push(self, frame, spelling=()):
        event = self.gate.push(self.head.step(frame))
        self.gate.alerts.clear()
        events = [event] if event else []
        if self.merger is None:
            return events
        events.extend(spelling)
        return [e for e in events if self.merger.push(e)]


def batch_margin(params, frames):
    """Causal, vectorized NumPy reference for ragged batches padded on the right."""
    from scipy.special import erf

    def linear(k, x):
        return x @ params[k + ".weight"].T + params[k + ".bias"]

    def norm(k, x):
        u = x - x.mean(-1, keepdims=True)
        return (
            u / np.sqrt((u * u).mean(-1, keepdims=True) + 1e-5) * params[k + ".weight"]
            + params[k + ".bias"]
        )

    def activation(x):
        return (0.5 * x) * (1 + erf(x * 0.7071067811865476))

    x = np.clip((frames - params["mean"]) * params["scale"], -6, 6)
    z = activation(linear("project", x))
    for j, d in enumerate((1, 2)):
        key = f"blocks.{j}."
        u = norm(key + "norm", z)
        buf = np.pad(u, ((0, 0), (2 * d, 0), (0, 0)))
        win = np.concatenate([buf[:, : -2 * d], buf[:, d:-d], u], axis=-1)
        z = z + linear(key + "finish", activation(linear(key + "mix", win)))
    logits = linear("out", norm("norm", z)).reshape(*frames.shape[:2], 3, 6)
    return logits[..., 1:] - logits[..., :1]
