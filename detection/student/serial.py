"""Incremental Earlybird checks on one audio stream. Single Mac, warm model.

Report the complete update through its irrevocable gate. No inter-example
batching, precomputed speech features or other models' outputs enter push().
"""

import argparse
import time
from collections import Counter

import numpy as np

from ..bird_end import active_trace
from ..cadence.policy import Gate
from ..earlybird_corpus import pcm
from ..recovery.predict import weights
from ..tokens import steps
from .compact import Detector
from .fresh_score import FRESH, MODES, grade, labels, stats, trace
from .shared import write


class Serial:
    def __init__(self, name, ms):
        import mlx.core as mx
        from ..bird_encoder import empty, encode, quantize, steady_masks
        from ..bird_live import head_step

        d = Detector(name)
        self.mx = mx
        self.ms = ms
        self.name = name
        self.rule = d.rules[ms]
        self.hop = d.hop
        self.engine = "direct" if d.direct else "student"
        self.pin = d.pin
        if d.direct:
            from ..recovery.live import Recovery

            self.control = Recovery(d.cfg, weights(d.cfg["net"]))
        after, masks = steady_masks(self.hop // 20)
        self.after = after
        self.ticks = [mx.array([i]) for i in range(after)]
        depth = sum(k.endswith(".mix.weight") for k in d.head)
        width = d.head["norm.weight"].size
        self.initial = empty(), [mx.zeros((2 << j, width)) for j in range(depth)]
        mx.eval(self.initial, self.ticks)

        def call(x, state, h, tick=None):
            taps, enc = (
                encode(d.enc, x, state, tick)
                if tick is not None
                else encode(d.enc, x, state, masks=masks)
            )
            q = quantize(taps)
            y, history = head_step(d.head, q, h, depth)
            return (q.reshape(-1) if d.direct else mx.array(0)), y, enc, history

        self.early = mx.compile(lambda x, a, h, t: call(x, a, h, t))
        self.steady = mx.compile(lambda x, a, h: call(x, a, h))
        self.reset()

    def reset(self):
        self.i = 0
        self.state, self.history = self.initial
        if self.engine == "direct":
            self.control.reset()
        else:
            self.control = Gate(self.rule)

    def push(self, packet):
        mx, j = self.mx, self.i
        assert packet.shape == (16 * self.hop,) and packet.dtype == np.float32
        tick = 20 + j * self.hop
        data = mx.array(packet).reshape(1, 1, -1)
        if j < self.after:
            x, y, self.state, self.history = self.early(
                data, self.state, self.history, self.ticks[j]
            )
        else:
            x, y, self.state, self.history = self.steady(data, self.state, self.history)
        mx.eval(x, y, self.state, self.history)
        self.i += 1
        m = np.asarray(y)
        if self.engine == "direct":
            alert = self.control.push(packet, np.asarray(x), m, tick)[0]
        else:
            alert = self.control.step(m, tick)
        return alert, m

    def run(self, r, rest):
        from ..bird_live import blocks

        audio = pcm(r)
        data = blocks(audio, steps(len(audio)) * (80 // self.hop), self.hop)
        self.reset()
        alerts, margins, costs = [], [], []
        for packet in data:
            start = time.perf_counter_ns()
            result, y = self.push(packet)
            costs.append((time.perf_counter_ns() - start) * 1e-6)
            margins.append(y)
            if result:
                alerts.append(result)
            if rest > 0 and self.i % 25 == 0:
                time.sleep(rest)
        active = active_trace(alerts, np.stack(margins), hop=self.hop)
        signal = [
            dict(time=t, label=c, active=[s for _, s, _ in active[t]])
            for c, t in alerts
        ]
        payload = dict(
            shift=0,
            samples=len(audio),
            events={str(self.ms): signal},
            extensions={str(self.ms): self.rule["extension"]},
            packets=len(data),
            activeSeconds=sum(costs) / 1000,
        )
        return payload, costs


def measure(name, ms, tags, rest):
    start = time.perf_counter()
    m = Serial(name, ms)
    for i in range(m.after + 3):
        m.push(np.zeros(16 * m.hop, np.float32))
    startup = time.perf_counter() - start
    out = dict(hop=m.hop, name=name, weights=m.pin, ms=ms, startup=startup)
    all_costs = []
    seconds = 0
    for tag in tags:
        matches = Counter()
        exact = {mode: [] for mode in MODES}
        control = {mode: [] for mode in MODES}
        for r in labels(tag):
            serial, costs = m.run(r, rest)
            reference = trace(r, m.engine, 0)
            assert m.pin == reference["weights"][str(ms)]
            all_costs.extend(costs)
            seconds += r["samples"] / 16_000

            def events(t):
                return {(e["label"], e["time"]) for e in t["events"][str(ms)]}

            matches["serial"] += len(events(serial))
            matches["batch"] += len(events(reference))
            matches["same"] += len(events(serial) & events(reference))
            for mode in MODES:
                exact[mode].append(grade(r, serial, m.engine, ms, mode))
                control[mode].append(grade(r, reference, m.engine, ms, mode))
                matches[mode + "EditDiff"] += (
                    exact[mode][-1]["cuts"] != control[mode][-1]["cuts"]
                )
        out[tag] = dict(
            alerts=matches,
            serial={k: stats(v) for k, v in exact.items()},
            batch={k: stats(v) for k, v in control.items()},
        )
        print(tag, name, dict(matches), out[tag]["serial"]["app"]["accepted"])
    c = np.array(all_costs)
    out["timing"] = dict(
        audio=seconds,
        packets=len(c),
        seconds=c.sum() / 1000,
        p50=float(np.percentile(c, 50)),
        p95=float(np.percentile(c, 95)),
        p99=float(np.percentile(c, 99)),
        over=int((c > m.hop).sum()),
        speed=seconds * 1000 / c.sum(),
    )
    print(name, ms, out["timing"])
    write(FRESH / f"serial-{name}-{ms}.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("direct", "student"))
    p.add_argument(
        "--tags", nargs="+", choices=("held", "other"), default=["held", "other"]
    )
    p.add_argument("--rest", type=float, default=0.04)
    a = p.parse_args()
    if a.method == "direct":
        measure("direct", 500, a.tags, a.rest)
    else:
        from .evaluate import locked

        for delay, cfg in locked()["primary"].items():
            measure(cfg["name"], int(delay), a.tags, a.rest)
