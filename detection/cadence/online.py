"""Bounded NumPy implementation of the classifier for streaming from the Mac."""

from collections import deque

import numpy as np

from ..direct import Incremental, gelu


class LiveHead(Incremental):
    def __init__(self, weights):
        self.params = weights
        width = len(weights["norm.bias"])
        self.cache = {}
        self.phase = 0
        self.slow = None
        for key, count in (("acoustic", 2), ("blocks", 4)):
            for i in range(count):
                n = 2 << (i)
                self.cache[f"{key}.{i}."] = deque([np.zeros(width, "f")] * n, maxlen=n)

    def residual(self, key, h):
        buf = self.cache[key]
        y = self.norm(key + "norm", h)
        z = np.concatenate((buf[0], buf[len(buf) // 2], y))
        buf.append(y)
        return h + self.linear(key + "finish", gelu(self.linear(key + "mix", z)))

    def project(self, key, x):
        assert x.shape == self.params[key + "_mean"].shape
        z = (x.astype(np.float32) - self.params[key + "_mean"]) * self.params[key + "_scale"]
        return gelu(self.linear(key, z.clip(-6, 6)))

    def step(self, fast, slow=None):
        if (self.phase == 0) != (slow is not None):
            raise ValueError("Expected new context on phase zero only")
        if self.phase == 0:
            self.slow = self.project("slow", slow)
        h = self.project("fast", fast)
        for i in range(2):
            h = self.residual(f"acoustic.{i}.", h)
        z = (
            gelu(self.linear("join", np.concatenate((h, self.slow))))
            + self.params["phase"][self.phase]
        )
        self.phase = (self.phase + 1) % 4
        for i in range(4):
            z = self.residual(f"blocks.{i}.", z)
        margins = self.linear("out", self.norm("norm", z)).reshape(15, 6)
        return margins[:, 1:] - margins[:, :1]
