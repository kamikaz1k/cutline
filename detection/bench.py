"""Single-stream replay of the selected classifier with the original and optimized encoder."""

import argparse
from collections import Counter
import time

import numpy as np
import mlx.core as mx

from . import nemotron as engine
from .corpus import ROOT, audio, dataset, write
from .direct import load_head, Signals, quantize
from .fast import CachedEncoder
from .live import blocks, Stream
from .progress import report
from .score import predictions, measure, output_path
from .signal import Detector


def sample(seconds=100):
    rows = dataset("dev")
    np.random.default_rng(9410).shuffle(rows)
    seq = []
    for r in rows:
        seq.append(r)
        if sum(x["samples"] for x in seq) >= 16000 * seconds:
            break
    return np.concatenate([audio(r) for r in seq]), audio(rows[-1])


def summary(costs):
    def stats(x):
        return {str(q): round(float(np.percentile(x, q)), 3) for q in (50, 90, 95, 99, 100)}

    delay = 0
    queued = []
    for value in costs:
        delay = max(0.0, delay - 80) + value
        queued.append(delay)
    return dict(
        steps=len(costs),
        pcm_ms=len(costs) * 80,
        compute_ms=stats(costs),
        queued_compute_ms=stats(queued),
        over_step=sum(int(x > 80) for x in costs),
        rtf=sum(costs) / (len(costs) * 80),
    )


def time_stream(create, source, warm, announce=True):
    test = create()
    for block in blocks(warm, 1):
        test.step(block)
    test = create()
    total = len(source) // 1280
    costs, events = [], []
    for i, b in enumerate(blocks(source, 1)):
        if i >= total:
            break
        t = time.perf_counter()
        step = test.step(b)
        costs.append((time.perf_counter() - t) * 1000)
        events.extend(step)
        if announce and (i % 100 == 0 or i + 1 == total):
            report(
                phase=5,
                chunk=80,
                done=i + 1,
                total=total,
                batch=i + 1,
                batches=total,
                elapsed=sum(costs) / 1000,
                eta=sum(costs) * (total - i - 1) / 1000 / (i + 1),
            )
    if len(costs) != total:
        raise ValueError("Missing stream steps")
    return summary(costs), events


def parity(net, dec, params, fast, split, count):
    rows = dataset(split)
    np.random.default_rng(179600).shuffle(rows)
    eligible = [r for r in rows if r["samples"] > 24000]
    chosen = [r for r in eligible if r["labels"]][: count // 2] + [
        r for r in eligible if not r["labels"]
    ][: count - count // 2]
    keys = ["head", "strict", "combo"]
    reference = {k: predictions(output_path(split, k), "early") for k in keys}
    actual = {k: {} for k in keys}
    stats = Counter()
    deltas = []
    total = sum(1 for r in chosen for _ in blocks(audio(r), 1))
    started = time.monotonic()
    fp = 0
    for j, r in enumerate(chosen):
        x = audio(r)
        ref = Stream(net, None, 1) if j < 3 and fast is not None else None
        active = Stream(net, dec, 1, fast)
        streams = {k: Signals(params, k) for k in keys}
        results = {k: [] for k in keys}
        for b in blocks(x, 1):
            features = []
            active.step(b, taps=features)
            taps = np.stack([np.asarray(h)[0, 0] for h in features])
            if ref is not None:
                baseline = []
                ref.step(b, taps=baseline)
                plain = np.stack([np.asarray(h)[0, 0] for h in baseline])
                deltas.append(float(np.mean(np.abs(taps.astype("f") - plain))))
            q = quantize(taps)
            for k, channel in streams.items():
                results[k].extend(channel.push(q, active.tracker.early))
            active.tracker.early.clear()
            active.tracker.closed.clear()
            fp += 1
        for k in keys:
            actual[k][r["id"]] = results[k]
            exp = reference[k][r["id"]]
            stats[k + "_same"] += int(results[k] == exp)
            stats[k + "_events"] += len(results[k])
            stats[k + "_ref"] += len(exp)
        if j % 4 == 0 or j + 1 == len(chosen):
            elapsed = time.monotonic() - started
            report(
                phase=5,
                chunk=80,
                done=fp,
                total=total,
                batch=fp,
                batches=total,
                elapsed=elapsed,
                eta=elapsed * (total - fp) / fp,
            )
    out = dict(clips=len(chosen), frames=fp, **dict(stats))
    if deltas:
        out.update(tap_mean_abs=float(np.mean(deltas)), tap_worst_frame_mean_abs=float(max(deltas)))
    if (
        fp != total
        or any(stats[k + "_same"] < 0.95 * len(chosen) for k in keys)
        or (deltas and np.mean(deltas) > 0.03)
    ):
        raise ValueError("Incremental mismatch " + str(out))
    for k in keys:
        out[k] = measure(chosen, actual[k], detail=False)
    print("QA", out, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=int, default=64)
    p.add_argument("--seconds", type=int, default=105)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--reference-only", action="store_true")
    args = p.parse_args()
    net = engine.load()
    params = load_head()
    dec = engine.Greedy(net)
    fast = CachedEncoder(net) if not args.reference_only else None
    qa = parity(net, dec, params, fast, args.split, args.clips)
    write(ROOT / ("stream-qa-" + args.split + ".json"), qa)
    source, warm = sample(args.seconds)
    runs = (
        [("head", None)]
        if args.reference_only
        else [("head", None), ("head", fast), ("combo", fast)]
    )
    first = None
    for mode, cache in runs:
        key = mode + "-reference" if cache is None and fast else mode

        def create(cache=cache, mode=mode):
            return Detector(net, dec, params, mode, cache)

        result, events = time_stream(create, source, warm)
        if mode == "head":
            if first is None:
                first = events
            else:
                result["reference_events_equal"] = events == first
        result.update(mode=mode, cached=bool(cache), peak_mib=mx.get_peak_memory() / 2**20)
        print(key, result, flush=True)
        write(ROOT / f"live-{key}.json", result)
        if key == mode:
            report(
                **{
                    mode + "_rtf": result["rtf"],
                    mode + "_compute": result["compute_ms"]["95"],
                    mode + "_over": result["over_step"],
                }
            )


if __name__ == "__main__":
    main()
