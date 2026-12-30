"""Independent continuous-stream check for the fixed layer 16 + 24 probe."""

import argparse
import math
import runpy
import time
from collections import deque

import numpy as np

from ..bird_io import digest, read
from ..direct import Incremental, gelu, quantize
from ..earlybird_corpus import write
from .common import BUDGETS, publish
from .continuous import DEST, audio, report
from .grading import pending
from .live import Gate, distribution
from .probe_eval import LOCK, locked, scores, weights
from .probe_inputs import NORM, ROOT


class TwoLayers(Incremental):
    """Three causal convolution blocks on a single closed frame. No text decoder."""

    def __init__(self):
        with np.load(weights("both"), allow_pickle=False) as f:
            super().__init__(dict(f))
        enabled = np.flatnonzero(self.params["scale"])
        np.testing.assert_array_equal(enabled, np.arange(40, 2088))
        with np.load(NORM, allow_pickle=False) as f:
            self.center, self.scale = f["center"], f["scale"]
        self.rule = locked()["selected"]["both"]
        self.reset()

    def reset(self):
        self.cache = [deque([np.zeros(160, np.float32)] * (2 * d), maxlen=2 * d) for d in (1, 2, 4)]
        self.gates = {ms: Gate(dict(self.rule[str(ms)], mix=1.0, original=None)) for ms in BUDGETS}

    def features(self, taps):
        raw = quantize(taps)
        return np.rint(((raw - self.center) * self.scale).clip(-6, 6) * 20).astype("i1")

    def step(self, frame):
        x = np.zeros(2200, "f")
        x[40:2088] = frame
        z = gelu(
            self.linear("project", np.clip((x - self.params["mean"]) * self.params["scale"], -6, 6))
        )
        for j, history in enumerate(self.cache):
            base = f"blocks.{j}."
            y = self.norm(base + "norm", z)
            u = np.concatenate((history[0], history[len(history) // 2], y))
            history.append(y)
            z = z + self.linear(base + "finish", gelu(self.linear(base + "mix", u)))
        p = self.linear("out", self.norm("norm", z)).reshape(12, 6)
        return p[:, 1:] - p[:, :1]

    def decide(self, values, tick):
        blank = np.zeros((8, 5), "f")
        return {ms: gate.push(blank, values, tick) for ms, gate in self.gates.items()}


def check_head():
    from .decision import adjusted, branches, events
    from .observations import clocks, inputs
    from .probe_eval import input_arrays

    model = TwoLayers()
    rows = inputs("dev")
    data, lens, off = input_arrays("dev")
    assert len(rows) == len(lens) and np.array_equal(clocks(rows)[0], lens)
    original = scores("dev", "both")
    # Random controls plus the first positives. No fitting or threshold changes.
    ids = np.unique(
        np.concatenate(
            [
                np.random.default_rng(573).choice(len(lens), size=32, replace=False),
                [i for i, r in enumerate(rows) if r["times"]][:32],
            ]
        )
    )
    error = 0.0
    n = 0
    tally = 0
    for i in ids:
        model.reset()
        block = slice(off[i], off[i] + lens[i])
        prev = original[block]
        values = np.stack([model.step(x) for x in data["layers"][block]])
        error = max(error, float(np.abs(values - prev).max()))
        n += len(values)
        live = [model.decide(x, 20 + j * 80) for j, x in enumerate(values)]
        for ms, cfg in model.rule.items():
            base, options = branches(data["m"][block], prev, np.array([0]), int(ms))
            z = adjusted(options[cfg["shape"]], cfg["penalty"])
            exp = events(
                base,
                z,
                np.arange(len(z)),
                np.zeros(len(z), np.int32),
                np.array([0]),
                cfg["threshold"],
            )
            signal = [r[int(ms)] for r in live if r[int(ms)]]
            assert signal == exp.get(0, [])
            tally += len(signal)
    assert error < 0.001 and tally > 0
    receipt = {
        "clips": len(ids),
        "updates": n,
        "alerts": tally,
        "maxError": error,
        "lock": digest(LOCK),
    }
    write(ROOT / "step-check.json", receipt)
    print(receipt, flush=True)


def run(source, rest):
    """Generate only decisions here. Reference events remain in the grading routine."""
    import mlx.core as mx

    from ..fast import CachedEncoder
    from ..live import Stream
    from ..nemotron import load

    ref, pcm = audio(source)
    assert read(ROOT / "step-check.json")["lock"] == digest(LOCK)
    n = 1 + math.ceil((len(pcm) + 48000 - 320) / 1280)
    samples = np.pad(pcm.astype("f") / 32768, (0, 320 + (n - 1) * 1280 - len(pcm)))
    net = load()
    mx.set_cache_limit(128 * 2**20)
    fast = CachedEncoder(net)
    model = TwoLayers()
    # Warm kernels with synthetic silence, then reset every live state.
    warm = Stream(net, None, 1, fast)
    for j in range(59):
        features = []
        warm.step(np.zeros(320 if not j else 1280, "f"), taps=features)
        taps = np.stack([np.asarray(v)[0, 0] for v in features])
        model.decide(model.step(model.features(taps)), 20 + 80 * j)
        if rest:
            time.sleep(rest)
    del warm
    model.reset()
    stream = Stream(net, None, 1, fast)
    inputs = np.empty((n, 2048), dtype="i1")
    times = np.empty(n)
    logs = {ms: [] for ms in BUDGETS}
    pos = 0
    for j in range(n):
        tick = 20 + 80 * j
        frame = samples[pos : tick * 16]
        pos = tick * 16
        start = time.perf_counter_ns()
        features = []
        stream.step(frame, taps=features)
        taps = np.stack([np.asarray(v)[0, 0] for v in features])
        inputs[j] = model.features(taps)
        alerts = model.decide(model.step(inputs[j]), tick)
        times[j] = (time.perf_counter_ns() - start) / 1e6
        for ms, event in alerts.items():
            if event:
                logs[ms].append(event)
        if (j + 1) % 250 == 0 or j + 1 == n:
            print(source, j + 1, n, "layer probe updates", flush=True)
            publish(layer_mix=int(source == "mix"), layer_progress=j + 1, layer_total=n)
        if rest:
            time.sleep(rest)
    assert pos == len(samples)
    out = DEST / (source + "-layers.npz")
    np.savez(out, x=inputs, times=times)
    write(
        out.with_suffix(".json"),
        {"sha": digest(out), "pcm": ref["pcmSha256"], "lock": digest(LOCK), "events": logs},
    )


def grade(source):
    path = DEST / (source + "-layers.npz")
    receipt = read(path.with_suffix(".json"))
    ref, _ = audio(source)
    assert (
        receipt["sha"] == digest(path)
        and ref["pcmSha256"] == receipt["pcm"]
        and receipt["lock"] == digest(LOCK)
    )
    with np.load(path, allow_pickle=False) as f:
        costs = f["times"]
    n = len(costs)
    waits = pending(costs, [n])
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    params = {"extension": 240}
    out = {
        "evidence": digest(path.with_suffix(".json")),
        "cost": distribution(costs),
        "slow": int((costs > 80).sum()),
        "maxWait": float(waits.max()),
        "results": {},
    }
    for ms in BUDGETS:
        events = receipt["events"][str(ms)]
        by_time = {}
        for name, delay in (("measured", waits), ("common", np.full(n, 8.0))):
            s = report(ref, params, events, np.zeros((n, 8, 5), "f"), delay, ms, scorer)
            by_time[name] = s
            print(ms, name, [s[k] for k in ("accepted", "open", "controlMS")], flush=True)
        out["results"][str(ms)] = by_time
    write(DEST / (source + "-layers-scores.json"), out)
    print(out["cost"], out["slow"], "steps over deadline", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["check", "mix", "test"])
    p.add_argument("--rest", type=float, default=0.04)
    args = p.parse_args()
    if args.source == "check":
        check_head()
    else:
        if not (DEST / (args.source + "-layers.json")).is_file():
            run(args.source, args.rest)
        grade(args.source)
