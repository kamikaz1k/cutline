"""Streaming recovery decision. Only past and present audio reach these calls."""

import time

import numpy as np

from ..bird_io import digest, read
from ..bird_policy import combine
from ..earlybird_corpus import pcm, write
from ..earlybird_stream import block_stream
from .calibrate import LOCK, locked
from .common import OUT
from .decision import adjusted, combine_evidence
from .grading import Corpus, adaptive
from .native import Stream
from .predict import scores, weights
from .spectrum import spectral


class Gate:
    def __init__(self, setting):
        self.setting = setting
        self.rule = adaptive(setting["ms"])["rule"]
        self.reset()

    def reset(self):
        self.prev = None
        self.next = [0] * 6

    def push(self, m, z, tick):
        rule = self.rule
        a = rule["smoothing"]
        cfg = self.setting
        p = combine(m[None], rule)[0]
        v = combine(z[None], rule)[0]
        b = 0.50 * z[8] + 0.30 * z[9] + 0.20 * z[11]
        if self.prev is not None:
            oldp, oldv, oldb, last = self.prev
            first = (1 - a) * p + a * oldp
            matched = (1 - a) * v + a * oldv
            broad = 0.84 * b + 0.16 * oldb
            confirm = 0.45 * last + 0.55 * broad
        else:
            first, matched, broad = p, v, b
            confirm = np.full_like(first, -100.0)
        self.prev = (p, v, b, first)
        streams = {
            "window": matched,
            "joint": 0.54 * matched + 0.46 * broad,
            "broad": broad,
            "wait": confirm,
            "base": first,
        }
        picked = combine_evidence(first, streams[cfg["shape"]], cfg["mix"])
        picked = adjusted(picked[None], cfg["penalty"])[0]
        k = int(picked.argmax())
        accept = picked[k] >= cfg["threshold"]
        if cfg["original"] is not None and first.max() >= cfg["original"]:
            k = int(first.argmax())
            accept = True
        if accept and tick >= self.next[k + 1]:
            self.next[k + 1] = tick + 720
            return [k + 1, tick]
        return None


class Recovery:
    def __init__(self, setting, path):
        self.gate = Gate(setting)
        self.verifier = Stream.load(path)

    def reset(self):
        self.verifier.reset()
        self.gate.reset()

    def push(self, audio, x, m, tick, timing=False):
        sound = spectral(audio[None]) if self.verifier.mask & 4 else None
        z, elapsed = self.verifier.push(m[None], x[None], sound, timing=timing)
        return self.gate.push(m, z[0], tick), z[0], elapsed


def distribution(x):
    return {
        "p50": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "mean": float(np.mean(x)),
        "n": len(x),
    }


def benchmark():
    from .decision import apply

    lock = locked()
    d = Corpus("dev")
    # Include all speech categories. Selection is deterministic and dev-only.
    subset = np.random.default_rng(3127).choice(len(d.rows), size=128, replace=False)
    raw = {i: block_stream(pcm(d.rows[i]), int(d.lens[i])) for i in subset}
    reports = {}
    matched = 0
    for name in sorted({r["net"] for r in lock["settings"] if r["net"]}):
        cfg = next(r for r in lock["settings"] if r["net"] == name)
        stream = Recovery(cfg, weights(name))
        original = scores("dev", name)
        margins = {}
        total = []
        overhead = []
        error = 0.0
        for i in subset:
            stream.reset()
            current = []
            for j, audio in enumerate(raw[i]):
                k = d.off[i] + j
                start = time.perf_counter_ns()
                _, out, cost = stream.push(audio, d.data["x"][k], d.m[k], 20 + j * 80, True)
                runtime = (time.perf_counter_ns() - start) * 1e-6
                current.append(out)
                total.append(runtime)
                overhead.append(runtime - float(cost[0]))
            v = np.stack(current)
            margins[int(i)] = v
            err = np.abs(original[d.off[i] : d.off[i] + d.lens[i]] - v)
            error = max(error, float(err.max()))
        assert error < 1e-4
        checked = 0
        for s in lock["settings"]:
            if s["net"] != name:
                continue
            gate = Gate(s)
            expected = apply(d, original, s)
            for i in subset:
                gate.reset()
                actual = [
                    e
                    for j, val in enumerate(margins[int(i)])
                    if (e := gate.push(d.m[d.off[i] + j], val, 20 + j * 80))
                ]
                assert expected.get(int(i), []) == actual, (i, s)
                checked += len(actual)
                matched += 1
        reports[name] = {
            "totalMS": distribution(total[24:]),
            "overheadMS": distribution(overhead[24:]),
            "maxError": error,
            "checked": checked,
        }
        print(
            name,
            round(reports[name]["totalMS"]["p50"], 4),
            round(reports[name]["totalMS"]["p95"], 4),
            "ms, events",
            checked,
            "max error",
            error,
            flush=True,
        )
    # Do not give a configuration an advantage from a faster individual timing sample.
    # Apply the largest p95 of all measured overheads with a lower bound of 1 ms on
    # top of each measured classifier update. The old primary timings remain unchanged.
    additional = max(1.0, max(d["overheadMS"]["p95"] for d in reports.values()))
    write(
        OUT / "timing.json",
        {"variants": reports, "clipProfiles": matched, "lock": digest(LOCK), "extraMS": additional},
    )
    print(matched, "clip-profiles matched, allowance", additional, "ms", flush=True)


def charge(d, name):
    from .grading import pending

    timing = read(OUT / "timing.json")
    assert timing["lock"] == digest(LOCK) and d.split == "test"
    if name is None:
        return d.waits
    costs = scores("test", name, timed=True)
    return pending(d.costs + costs.astype(np.float64) + timing["extraMS"], d.lens)


if __name__ == "__main__":
    benchmark()
