"""One causal score per word class. Only the development sweep chooses a rule."""

import numpy as np

from ..recovery.decision import reduce_scores, select, smooth

CAPS = {
    100: {"strict": (9, 3), "primary": (14, 5), "matched": (20, 8), "adaptive": (20, 8)},
    250: {"strict": (9, 4), "primary": (16, 8), "matched": (20, 9), "adaptive": (20, 15)},
    500: {"strict": (9, 4), "primary": (14, 7), "matched": (20, 9), "adaptive": (20, 16)},
}
REFERENCES = {100: "adaptive", 250: "direct-adaptive_limit", 500: "nemotron"}


def views(z):
    # A larger logit margin means stronger evidence relative to background.
    early = 0.42 * z[:, 0] + 0.27 * z[:, 6] + 0.31 * z[:, 13]
    mid = 0.40 * z[:, 1] + 0.40 * z[:, 7] + 0.20 * z[:, 11]
    late = 0.52 * z[:, 2] + 0.20 * z[:, 12] + 0.28 * z[:, 14]
    broad = 0.46 * z[:, 8] + 0.24 * z[:, 9] + 0.30 * z[:, 14]
    return early, mid, late, broad


def combine(z, marks, mode):
    early, mid, late, broad = marks
    if mode == "onset":
        return np.maximum.reduce((early + 2.75, mid + 0.75, late - 1, broad - 0.5, z[:, 3] - 3))
    if mode == "opening":
        return np.maximum.reduce(
            (0.5 * early + 0.5 * z[:, 11] + 1.5, mid, late - 0.75, broad, z[:, 3] - 3)
        )
    if mode == "middle":
        return np.maximum.reduce((early - 0.75, mid + 1.5, late, broad, z[:, 3] - 2))
    if mode == "deadline":
        return np.maximum.reduce(
            (mid + 0.5, 0.55 * late + 0.45 * z[:, 12] + 0.75, broad, z[:, 3] - 1)
        )
    if mode == "late":
        return np.maximum.reduce((mid - 1.5, late + 1, broad, z[:, 3] - 1))
    if mode == "broad":
        return broad
    if mode == "mixed":
        return 0.54 * np.maximum.reduce((early, mid, late, z[:, 3] - 2)) + 0.46 * broad
    raise ValueError(mode)


MODES = {
    100: ("onset", "opening", "middle", "mixed", "broad"),
    250: ("opening", "middle", "deadline", "mixed", "broad"),
    500: ("middle", "deadline", "late", "mixed", "broad"),
}


def values(z, off, cfg):
    x = combine(z, views(z), cfg["mode"])
    y = smooth(x, off, cfg["smooth"]).copy()
    y[:, 1] -= cfg["penalty"]
    return reduce_scores(y)


def fire(v, c, owners, off, threshold):
    idx = np.flatnonzero(v >= threshold)
    return select(c[idx], idx, owners, off)


def predict(z, off, owners, cfg):
    return fire(*values(z, off, cfg), owners, off, cfg["threshold"])


class Gate:
    """Separate from the vectorized evaluator. Expects one closed 80 ms tick."""

    def __init__(self, rule):
        self.rule = rule
        self.last = None
        self.clock = 20
        self.next = [0] * 6

    def step(self, m, t):
        assert t == self.clock and m.shape == (15, 5)
        self.clock += 80
        z = m[None]
        raw = combine(z, views(z), self.rule["mode"])[0]
        a = self.rule["smooth"]
        score = raw.copy() if self.last is None else (1 - a) * raw + a * self.last
        self.last = raw
        score[1] -= self.rule["penalty"]
        k = int(score.argmax())
        if score[k] >= self.rule["threshold"] and t >= self.next[k + 1]:
            self.next[k + 1] = t + 720
            return [k + 1, t]
        return None
