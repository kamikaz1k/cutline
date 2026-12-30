"""Serial, source-clock replay of the locked classifier with the measured service queue."""

import argparse
import hashlib
import math
import runpy
import time
import wave
from pathlib import Path

import numpy as np

from .bird_data import BUDGETS, PILOT, WEIGHTS, manifest, progress, read
from .earlybird_corpus import digest, pcm, verify_order, write
from .earlybird_metrics import differences
from .tokens import steps

BASE = Path("artifacts/podcasts/paired")
CLOCK = time.perf_counter_ns


def run_stream(detector, x, nticks, pace=False, notify=None):
    from .bird_live import blocks

    detector.reset()
    hop = detector.hop
    data = blocks(x, nticks, hop)
    last = 0
    service = []
    margins = []
    events = []
    delays = {}
    start = CLOCK()
    for i, z in enumerate(data):
        t = i * hop + 20
        due = t * 1000000
        if pace:
            wait = start + due - CLOCK()
            if wait > 0:
                time.sleep(wait / 1e9)
        begin = CLOCK()
        event, margin = detector.push(z, t)
        cost = CLOCK() - begin
        dispatch = begin - start if pace else max(last, due)
        last = dispatch + cost
        if event:
            assert t == event[1]
            events.append(event)
            delays[t] = (last - due) / 1e6
        service.append([cost / 1e6, (dispatch - due) / 1e6])
        margins.append(margin.copy())
        if notify and (i % 500 == 499 or i + 1 == nticks):
            notify(i + 1)
    return events, delays, np.array(service), np.stack(margins)


def speed(costs):
    c, q = costs.T
    return {
        "count": len(c),
        "p50": float(np.median(c)),
        "p95": float(np.percentile(c, 95)),
        "p99": float(np.percentile(c, 99)),
        "mean": float(np.mean(c)),
        "lag99": float(np.percentile(q, 99)),
        "lagMax": float(q.max()),
        "over80": int((c > 80).sum()),
    }


def verify(detector, cfg):
    """Compare the CPU training implementation, cached batch inputs and live MLX gates."""
    import mlx.core as mx

    from .bird_features import Features
    from .bird_live import head_step
    from .bird_policy import LiveGate

    features = Features("train", partial=2)
    ref = np.load(PILOT / f"run-{cfg['run']:02d}" / "train-check.npy", allow_pickle=False)
    deltas = []
    step_errors = []
    fast = mx.compile(lambda x, h: head_step(detector.head, x, h, detector.depth))
    for i in range(4):
        row = features.rows[i]
        truth = ref[features.offsets[i] : features.offsets[i] + features.lens[i]]
        cached = features.get(0)[features.offsets[i] : features.offsets[i] + features.lens[i]]
        h = detector.zero_head
        predicted = []
        for z in cached:
            yy, h = fast(mx.array(z), h)
            mx.eval(yy, h)
            predicted.append(np.asarray(yy))
        diff = np.abs(np.stack(predicted) - truth)
        assert diff.max() < 0.002, diff.max()
        deltas.append(float(diff.max()))
        events, _times, service, raw = run_stream(detector, pcm(row), len(cached))
        if "base" in cfg:
            from .bird_batch import batched
            from .bird_live import blocks

            x = mx.array(blocks(pcm(row), len(cached))[None])
            truth = np.asarray(batched(detector.weights, detector.head, x))[0]
        gate = LiveGate(cfg["rule"])
        assert [e for j, y in enumerate(raw) if (e := gate.push(y, j * 80 + 20))] == events
        assert np.isfinite(raw).all()
        # Serial half-precision kernels can round differently. Report the actual difference.
        step_errors.extend(np.abs(raw - truth).mean(axis=(1, 2)).tolist())
    result = {
        "cpuVsMLXMaxMargin": max(deltas),
        "cachedVsLiveMeanMargin": float(np.mean(step_errors)),
        "service": speed(service),
    }
    print("Train check", result, flush=True)
    cadence_check(detector, tuned="base" in cfg)
    return result


def cadence_check(detector, tuned=False):
    """At common cutoff times the three schedules must see equivalent features."""
    import mlx.core as mx

    from .bird_batch import batched
    from .bird_encoder import encode
    from .bird_live import Stream

    with np.load(PILOT / "reference.npz") as ref:
        raw, expected = ref["x"], ref["y"]
    if tuned:
        expected = np.asarray(encode(detector.weights, mx.array(raw))[0]).astype("f")
    for hop in (80, 40, 20):
        ratio = 80 // hop
        x = raw.reshape(len(raw), -1, hop * 16)
        y = np.array(encode(detector.weights, mx.array(x))[0]).astype("f")
        difference = np.linalg.norm(y[:, ratio - 1 :: ratio] - expected) / np.linalg.norm(expected)
        assert difference < 0.02, difference
        before = batched(detector.weights, detector.head, mx.array(x[:1]))
        z = x[:1].copy()
        cut = len(z[0]) // 2 + 1
        z[:, cut:] = np.random.default_rng(333).normal(size=z[:, cut:].shape)
        changed = batched(detector.weights, detector.head, mx.array(z))
        assert np.array_equal(np.asarray(before)[:, :cut], np.asarray(changed)[:, :cut])
        serial = Stream(detector.weights, detector.head, detector.rule, hop)
        serial.warm()
        signals = []
        times = []
        for i, frame in enumerate(x[0]):
            start = CLOCK()
            signals.append(serial.push(frame, 20 + i * hop)[1].copy())
            times.append((CLOCK() - start) / 1e6)
        gap = np.abs(np.stack(signals) - np.array(before)[0])
        print(
            "Update",
            hop,
            "encoder relative error",
            float(difference),
            "mean margin error",
            float(gap.mean()),
            "p50 ms",
            round(float(np.median(times)), 3),
            flush=True,
        )
        assert np.isfinite(gap).all() and gap.mean() < 0.1


def continuous(detector, folder, pace=False):
    ref = read(BASE / "test-reference.json")
    with wave.open(str(BASE / "test.wav")) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes()) == (
            1,
            16000,
            2,
            ref["samples"],
        )
        raw = f.readframes(f.getnframes())
        assert hashlib.sha256(raw).hexdigest() == ref["pcmSha256"]
    x = np.frombuffer(raw, dtype="<i2").astype("f") / 32768
    clock = time.monotonic()
    n = 1 + math.ceil((len(x) + 48000 - 320) / (detector.hop * 16))

    def notify(i):
        progress(9, i, n, clock, pace=int(pace), hop=detector.hop)

    notify(0)
    alerts, delays, cost, signals = run_stream(detector, x, n, pace, notify)
    events = [{"label": c, "heard": t, "ready": t + math.ceil(delays[t])} for c, t in alerts]
    assert n == 14504 if detector.hop == 80 else n > 14504
    name = "paced" if pace else "continuous"
    np.savez(folder / (name + ".npz"), cost=cost, signals=signals)
    paired = runpy.run_path("podcasts/Scripts/score-earlybird.py")
    nemo = read(BASE / "test-nemotron.json")
    report = {
        "speed": speed(cost),
        "alerts": events,
        "pcm": ref["pcmSha256"],
        "paced": pace,
        "budgets": {},
    }
    for ms in BUDGETS:
        out, a = paired["score"](ref, events, ms)
        baseline, b = paired["score"](ref, nemo["alerts"], ms)
        report["budgets"][ms] = {
            "detector": out,
            "reference": baseline,
            "paired": differences(a, b),
        }
        print(
            name,
            ms,
            out["matching"]["full"],
            out["matching"]["accepted"],
            out["player"]["controlMS"],
            flush=True,
        )
    print("Service", report["speed"], flush=True)
    from .bird_presets import continuous_profiles

    report["profiles"] = continuous_profiles(
        read(folder / "detector.json"),
        events,
        ref,
        paired["ORIGINAL"],
        signals,
        cost,
        paired["score"],
        detector.hop,
    )
    write(folder / (name + ".json"), report)
    prefix = ("paced" if pace else "queue") + str(detector.hop) + "_"
    result = {
        prefix + "ms": report["speed"]["p50"],
        "paired_n": out["matching"]["targets"],
        "reference_ms": nemo["computeP50MS"],
    }
    for ms in BUDGETS:
        result[prefix + str(ms)] = report["budgets"][ms]["detector"]["matching"]["accepted"]
        result[prefix + "open" + str(ms)] = report["budgets"][ms]["detector"]["player"]["missed"]
        result["reference_open" + str(ms)] = report["budgets"][ms]["reference"]["player"]["missed"]
        result[prefix + "alt" + str(ms)] = report["profiles"][f"delay{ms}_f20"][ms]["adaptive"][
            "accepted"
        ]
        result["reference_" + str(ms)] = report["budgets"][ms]["reference"]["matching"]["accepted"]
    progress(9, n, n, clock, pace=int(pace), hop=detector.hop, **result)


def isolated(detector, folder, limit):
    from .bird_end import active_trace
    from .bird_presets import replay

    presets = read(folder / "detector.json").get("profiles", {})
    rows = manifest("test")
    order = verify_order(rows)
    selected = rows[:limit]
    n = sum(steps(r["samples"]) for r in selected)
    start = time.monotonic()
    done = initial = 0
    hop = detector.hop
    assert hop == 80
    for i in range(0, len(selected), 30):
        batch = selected[i : i + 30]
        dest = folder / f"live-{i:05d}.json"
        data = dest.with_suffix(".npy")
        if dest.exists():
            info = read(dest)
            assert info["order"] == order and info["timing"] == digest(data)
            assert [r["id"] for r in batch] == [r["id"] for r in info["rows"]]
            initial += sum(steps(r["samples"]) for r in batch)
            done = initial
            continue
        records = []
        costs = []
        for r in batch:
            signals, delays, svc, margins = run_stream(detector, pcm(r), steps(r["samples"]))
            trace = active_trace(signals, margins, waits=svc.sum(axis=1))
            extra = {k: replay(margins, svc, v) for k, v in presets.items()}
            records.append(
                {"id": r["id"], "events": {"pilot": signals}, "times": delays, "active": trace}
            )
            costs.append(svc)
            records[-1]["profiles"] = extra
            done += len(svc)
        arr = np.concatenate(costs)
        np.save(data, arr[:, 0], allow_pickle=False)
        write(dest, {"order": order, "rows": records, "timing": digest(data), "speed": speed(arr)})
        progress(
            8,
            done,
            n,
            start,
            initial,
            clips=i + len(batch),
            batch=i // 30 + 1,
            batches=math.ceil(len(selected) / 30),
        )
        if i % 300 == 0 or i + len(batch) == len(selected):
            dt = time.monotonic() - start
            print(
                "Serial replay",
                i + len(batch),
                len(selected),
                done,
                n,
                round(dt, 1),
                "ETA seconds",
                round(dt * (n - done) / (done - initial)),
                "p50",
                round(np.median(arr[:, 0]), 2),
                flush=True,
            )


def main():
    import mlx.core as mx

    from .bird_live import load_detector

    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["verify", "continuous", "paced", "isolated"])
    p.add_argument("--config", type=Path, default=WEIGHTS / "detector.json")
    p.add_argument("--limit", type=int, default=10610)
    p.add_argument("--folder", type=Path, default=PILOT / "serial")
    args = p.parse_args()
    mx.set_cache_limit(96 * 2**20)
    cfg = read(args.config)
    detector = load_detector(args.config)
    detector.warm()
    if args.mode == "verify":
        verify(detector, cfg)
        return
    if cfg["hop"] == 80:
        assert args.config == WEIGHTS / "detector.json"
    else:
        hop = cfg["hop"]
        assert hop in (20, 40) and args.mode in ("continuous", "paced")
        assert (
            args.config == WEIGHTS / f"clock-{hop}.json" and args.folder == PILOT / f"serial-{hop}"
        )
        assert cfg["primary"] == digest(WEIGHTS / "detector.json")
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    sealed = folder / "detector.json"
    if sealed.exists():
        assert read(sealed) == cfg
    else:
        write(sealed, cfg)
    if args.mode == "isolated":
        assert args.limit % 30 == 0 or args.limit == 10610
        isolated(detector, folder, args.limit)
    else:
        continuous(detector, folder, args.mode == "paced")


if __name__ == "__main__":
    main()
