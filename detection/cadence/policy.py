"""The same decision family on two clocks, with a cooldown expressed in milliseconds."""

import numpy as np

from ..nemotune.policy import combine, views
from ..recovery.decision import reduce_scores, smooth

CAPS = {
    100: {"strict": (9, 3), "primary": (14, 5), "matched": (20, 7)},
    250: {"strict": (10, 4), "primary": (16, 6), "matched": (21, 9)},
    500: {"strict": (9, 4), "primary": (14, 7), "matched": (20, 9)},
}
HOPS = (20, 80)
COOLDOWN = 720


def fire(values, labels, d, threshold, thin=False):
    """Earliest crossing, before playback. Optionally ignore 3/4 of the opportunities."""
    if thin:
        assert d.hop == 20 and np.all(d.off % 4 == 0)
    step = 4 if thin else 1
    hits = step * np.flatnonzero(values[::step] >= threshold)
    events = {}
    ready = {}
    for j, owner in zip(hits, d.owners[hits], strict=True):
        i, c = int(owner), int(labels[j])
        t = 20 + int(j - d.off[i]) * d.hop
        if ready.get((i, c), 0) <= t:
            events.setdefault(i, []).append([c, t])
            ready[i, c] = t + COOLDOWN
    return events


def predict(d, cfg, thin=False):
    assert d.hop == cfg["hop"]
    raw = combine(d.m, views(d.m), cfg["mode"])
    mat = smooth(raw, d.off, cfg["smooth"])
    mat[:, 1] -= cfg["penalty"]
    v, c = reduce_scores(mat)
    return fire(v, c, d, cfg["threshold"], thin)


def cutoffs(values, labels, d, indices, limits):
    """Find each boundary after cooldown. Ties are included or excluded together."""
    if d.split != "dev":
        raise ValueError("Only development data may set thresholds")
    assert len(indices) > max(limits)
    n = min(len(indices), 1024)
    scores = values[indices]
    while True:
        top = np.argpartition(scores, len(indices) - n)[-n:]
        order = top[np.argsort(-scores[top], kind="stable")]
        table = {}
        count = 0
        previous = None
        hits = {}
        for pos in order:
            j = indices[pos]
            val = scores[pos]
            if previous is None or val < previous:
                upper = previous
            previous = val
            key = (int(d.owners[j]), int(labels[j]))
            times, old = table.get(key, ([], 0))
            times.append(int(j))
            cnt, start = 0, -1
            for k in sorted(times):
                if k >= start:
                    start = k + COOLDOWN // d.hop
                    cnt += 1
            assert old <= cnt <= old + 1
            if old != cnt and count in limits:
                # float32 comparison must reject val and accept upper when available.
                above = float(np.nextafter(val, np.float32(np.inf)))
                hits[count] = (
                    above if upper is None else max(above, (float(upper) + float(val)) / 2)
                )
            table[key] = times, cnt
            count += cnt - old
            if count > max(limits):
                assert set(hits) == set(limits)
                return hits
        if n == len(indices):
            raise ValueError("Not enough control events")
        n = min(n * 2, len(indices))


class Gate:
    """An independent serial implementation for checking the replay and streaming."""

    def __init__(self, rule, thin=False):
        self.rule = rule
        self.hop = rule["hop"]
        assert self.hop in HOPS and (not thin or self.hop == 20)
        self.thin = thin
        self.last = None
        self.clock = 20
        self.next = [0] * 6

    def step(self, m, t):
        assert t == self.clock and m.shape == (15, 5)
        self.clock += self.hop
        z = m[None]
        raw = combine(z, views(z), self.rule["mode"])[0]
        a = self.rule["smooth"]
        score = raw.copy() if self.last is None else (1 - a) * raw + a * self.last
        self.last = raw
        if self.thin and (t - 20) % 80:
            return None
        score[1] -= self.rule["penalty"]
        k = int(score.argmax())
        if score[k] >= self.rule["threshold"] and t >= self.next[k + 1]:
            self.next[k + 1] = t + COOLDOWN
            return [k + 1, t]
        return None
