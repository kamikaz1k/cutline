"""Bounded one-stream replay with live alerts, observed compute, and recoverable progress."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .corpus import ROOT, digest, write
from .direct import USE_TEXT, load_head, Incremental, quantize
from .field import recordings, wave, SETS
from .gate import Gate, Merge
from .progress import report
from .score import measure, predictions, output_path
from .tokens import steps

POLICIES = ("head", "strict", "balanced", "assisted", "combo", "blend", "blendtext")
TEACHERS = (*POLICIES, "nemo80fast")
PATH = Path("models/detection")


class LivePolicies:
    """Evaluate several fixed settings from one encoder pass, in exact input order."""

    def __init__(self, net, dec, fast, settings):
        from .live import Stream

        self.stream = Stream(net, dec, 1, fast)
        params, rules = settings
        self.classifier = Incremental(params)
        self.gates = {k: Gate(rules[k]) for k in POLICIES}
        self.mergers = {k: Merge() for k in USE_TEXT}

    def step(self, x):
        features = []
        self.stream.step(x, taps=features)
        taps = np.stack([np.asarray(v)[0, 0] for v in features])
        margin = self.classifier.step(quantize(taps))
        text = self.stream.tracker.early.copy()
        self.stream.tracker.early.clear()
        self.stream.tracker.closed.clear()
        result = {"nemo80fast": text}
        for key, gate in self.gates.items():
            event = gate.push(margin)
            gate.alerts.clear()
            events = [event] if event else []
            if key in self.mergers:
                events = [e for e in events + text if self.mergers[key].push(e)]
            result[key] = events
        return result


def chunks(x):
    """Match live PCM framing, including the rounded, fully charged silent tail."""
    n = steps(len(x))
    padded = np.pad(x, (0, (n - 1) * 1280 + 320 - len(x)))
    yield padded[:320]
    yield from padded[320:].reshape(-1, 1280)


def process(x, create, modes):
    model = create()
    costs = []
    wait = 0.0
    times = {}
    events = {m: [] for m in modes}
    for i, block in enumerate(chunks(x)):
        start = time.perf_counter()
        out = model.step(block)
        elapsed = (time.perf_counter() - start) * 1e3
        if len(modes) == 1:
            out = {modes[0]: out}
        costs.append(elapsed)
        wait = max(0.0, wait - 80.0) + elapsed
        tick = i * 80 + 20
        for m in modes:
            for c, t in out[m]:
                if t != tick:
                    raise ValueError("Backdated alarm")
                events[m].append([c, t])
                times[t] = wait
    return events, times, np.asarray(costs, dtype=np.float32)


def configure(variant):
    if variant in ("teacher", "reference", "int8", "int4"):
        from . import nemotron as engine
        from .fast import CachedEncoder

        if variant in ("int8", "int4"):
            from .compress import load_reduced

            net = load_reduced(int(variant[3:]))
        else:
            net = engine.load()
        dec = engine.Greedy(net)
        fast = CachedEncoder(net) if variant != "reference" else None
        params = load_head()
        return lambda: LivePolicies(net, dec, fast, params), TEACHERS
    from .tiny import load_tiny, SmallDetector

    params = load_tiny(variant)
    return lambda: SmallDetector(params), (variant,)


def order_hash(rows):
    fields = ["id", "samples", "labels", "times", "sha256"]
    data = [{k: r[k] for k in fields if k in r} for r in rows]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def setup(rows, variant, folder):
    from .tiny import FILES

    if variant in FILES:
        names = [FILES[variant] + ".json"]
    else:
        names = [
            "early-head.json",
            "early-presets.json",
            "early-smooth.json",
            "nemotron-3.5-asr-streaming-0.6b/model.safetensors",
        ]
    if variant in ("int8", "int4"):
        names.append(f"encoder-{variant[3:]}.json")
    inputs = dict(
        variant=variant,
        order=order_hash(rows),
        weights={k: digest(PATH / k) for k in names},
        format="bounded-live-1",
        code=digest(Path(__file__)),
    )
    path = folder / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != inputs:
        raise ValueError("Replay inputs changed, choose a new name")
    write(path, inputs)


def comparison(rows, live, mode, split):
    baseline = predictions(output_path(split, mode), "early")
    counts = Counter(clips=len(rows))
    delta = []
    for r in rows:
        key = r["id"]
        a = live[key]
        b = baseline[key]
        if mode == "nemo80fast":
            b = [[c, t - 80] for c, t in b]
        counts.update(
            identical=int(a == b),
            ref_events=len(b),
            live_events=len(a),
            same_classes=int([x[0] for x in a] == [x[0] for x in b]),
        )
        if [x[0] for x in a] == [x[0] for x in b]:
            delta.extend(t[1] - u[1] for t, u in zip(a, b, strict=True) if t != u)
        else:
            counts.update(
                live_only=sum((Counter(c for c, _ in a) - Counter(c for c, _ in b)).values()),
                batch_only=sum((Counter(c for c, _ in b) - Counter(c for c, _ in a)).values()),
            )
    return dict(counts, time_changes=Counter(delta))


def stats(costs):
    return dict(
        steps=len(costs),
        over=int((costs > 80).sum()),
        rtf=float(costs.mean(dtype=np.float64) / 80),
        compute_ms={
            str(k): round(float(np.percentile(costs, k)), 4) for k in (50, 90, 95, 99, 100)
        },
    )


def summarize(folder, rows, records, modes, cohort, files):
    if len(records) != len(rows) or [r["id"] for r in records] != [r["id"] for r in rows]:
        raise ValueError("Incomplete replay")
    timing = {r["id"]: {int(t): dt for t, dt in r["times"].items()} for r in records}
    costs = np.concatenate([np.load(f, allow_pickle=False) for f in files])
    result = dict(
        recordings=len(rows),
        hours=sum(r["samples"] for r in rows) / 57600000,
        **stats(costs),
        policies={},
    )
    for mode in modes:
        alerts = {r["id"]: r["events"][mode] for r in records}
        metrics = measure(rows, alerts, compute=timing, detail=False)
        item = dict(observed=metrics, input=measure(rows, alerts, detail=False))
        if cohort in ("check", "podcasts", "positives"):
            item["comparison"] = comparison(
                rows, alerts, mode, "dev" if cohort == "check" else "test"
            )
        result["policies"][mode] = item
        print(
            cohort,
            mode,
            "timed",
            metrics["timed_hits"],
            "/",
            metrics["timed_targets"],
            "500 ms",
            metrics["by500"],
            "clean",
            metrics["clean_alarms"],
            "false/h",
            metrics["clean_rate"],
            "comparison",
            item.get("comparison", {}),
            flush=True,
        )
    write(folder / "summary.json", result)
    print(cohort, stats(costs), flush=True)
    return result


def run(cohort, variant, create, modes, args):
    rows = recordings(cohort)
    folder = ROOT / "replay" / (args.name or variant) / cohort
    folder.mkdir(exist_ok=True, parents=True)
    setup(rows, variant, folder)
    total = sum(steps(r["samples"]) for r in rows)
    start = time.monotonic()
    records = []
    files = []
    offset = 0
    done = 0
    fresh = 0
    while offset < len(rows):
        end = offset
        length = 0
        while end < len(rows) and length < 2200:
            length += steps(rows[end]["samples"])
            end += 1
        dest = folder / f"live-{offset:05}.json"
        path = dest.with_suffix(".npy")
        files.append(path)
        if dest.exists():
            shard = json.loads(dest.read_text())
            if digest(path) != shard["timing"]:
                raise ValueError("Replay timing changed")
        else:
            items = []
            durations = []
            for j in range(offset, end):
                r = rows[j]
                x = wave(r)
                events, times, costs = process(x, create, modes)
                items.append(dict(id=r["id"], events=events, times=times))
                durations.append(costs)
                if len(costs) != steps(r["samples"]):
                    raise ValueError("Step count mismatch")
                fresh += len(costs)
                elapsed = time.monotonic() - start
                if not args.quiet and (j + 1 == end or j % 8 == 0):
                    n = done + sum(map(len, durations))
                    report(
                        phase=9,
                        done=n,
                        total=total,
                        batch=j + 1,
                        batches=len(rows),
                        chunk=80,
                        field_set=SETS.index(cohort) + 1,
                        field_model=[
                            "teacher",
                            "reference",
                            "student",
                            "labels",
                            "int8",
                            "int4",
                        ].index(variant)
                        + 1,
                        elapsed=elapsed,
                        eta=elapsed * (total - n) / max(1, fresh),
                    )
            np.save(path, np.concatenate(durations), allow_pickle=False)
            shard = dict(timing=digest(path), rows=items)
            write(dest, shard)
        records.extend(shard["rows"])
        done += length
        offset = end
        print(
            cohort,
            variant,
            end,
            "/",
            len(rows),
            "frames",
            done,
            "/",
            total,
            "sec",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return summarize(folder, rows, records, modes, cohort, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts", nargs="+", choices=SETS)
    p.add_argument(
        "--variant",
        default="teacher",
        choices=["teacher", "reference", "labels", "student", "int8", "int4"],
    )
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--name")
    args = p.parse_args()
    if args.name and not args.name.replace("-", "").isalnum():
        p.error("Unexpected run name")
    create, modes = configure(args.variant)
    # Warm kernels only. All model state resets at a recording boundary.
    process(np.zeros(90000, np.float32), create, modes)
    for cohort in args.cohorts:
        run(cohort, args.variant, create, modes, args)


if __name__ == "__main__":
    main()
