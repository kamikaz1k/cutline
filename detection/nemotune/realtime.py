"""One frame in, optional alerts out. No clip metadata or labels during streaming."""

from collections import deque

import numpy as np

from ..direct import Incremental, gelu
from .policy import Gate, predict


class Head(Incremental):
    """Causal NumPy version of the three-block PyTorch head, including zero padding."""

    def __init__(self, weights):
        self.params = weights
        width = len(weights["norm.bias"])
        assert weights["project.weight"].shape == (width, 4096)
        assert weights["out.weight"].shape == (90, width)
        self.cache = [
            deque([np.zeros(width, np.float32)] * (2 * d), maxlen=2 * d) for d in (1, 2, 4)
        ]

    def step(self, frame):
        if frame.shape != (4096,):
            raise ValueError("Expected one vector containing layers 12, 16, 20 and 24")
        u = np.clip((frame - self.params["mean"]) * self.params["scale"], -6, 6)
        h = gelu(self.linear("project", u))
        for j, previous in enumerate(self.cache):
            block = f"blocks.{j}."
            y = self.norm(block + "norm", h)
            x = np.concatenate((previous[0], previous[len(previous) // 2], y))
            previous.append(y)
            h = h + self.linear(block + "finish", gelu(self.linear(block + "mix", x)))
        p = self.linear("out", self.norm("norm", h)).reshape(15, 6)
        return p[:, 1:] - p[:, :1]


def batch_events(z, cfg):
    owners = np.zeros(len(z), np.int32)
    return predict(z, np.array([0]), owners, cfg).get(0, [])


class Detector:
    """Keep one bounded attention cache, one head and gates for the chosen delays."""

    def __init__(self, net, encoder, params, settings):
        from ..live import Stream

        self.encoder = Stream(net, None, 1, encoder)
        self.head = Head(params)
        self.gates = {ms: Gate(cfg) for ms, cfg in settings.items()}
        self.clock = 20

    def push(self, samples):
        taps = []
        self.encoder.step(samples, taps=taps)
        z = np.concatenate([np.asarray(v)[0, 0] for v in taps]).astype("f")
        score = self.head.step(z)
        alerts = {ms: g.step(score, self.clock) for ms, g in self.gates.items()}
        self.clock += 80
        return score, alerts, z
