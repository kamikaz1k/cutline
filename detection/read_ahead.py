"""Replay measured service times for already decoded recordings with bounded read-ahead."""

import argparse
from collections import Counter
import json

import numpy as np

from .corpus import ROOT, digest, write
from .field import recordings
from .replay import order_hash
from .tokens import steps


def schedule(costs, samples, start_ms=99, look_ms=500, lead_ms=1000):
    """Finish every decision up through p + look_ms before the listener reaches p."""
    if start_ms < 0 or not 0 < look_ms <= lead_ms or samples <= 0:
        raise ValueError("Invalid playout limits")
    values = np.asarray(costs, np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected a vector of service times")
    ticks = 20 + 80 * np.arange(len(values), dtype=np.float64)
    if not len(ticks) or ticks[-1] + 80 <= samples / 16 + look_ms:
        raise ValueError("Replay stopped before last relevant decision")
    # No padded tick beyond the final sample's look-ahead can help.
    used = ticks < samples / 16 + look_ms
    ticks, values = ticks[used], values[used]
    release = np.where(ticks <= lead_ms, 0.0, start_ms + ticks - lead_ms)
    spent = np.cumsum(values)
    finish = spent + np.maximum.accumulate(release - (spent - values))
    due = start_ms + np.maximum(ticks - look_ms, 0)
    gap = np.maximum(0, finish - due)
    initial = ticks <= look_ms
    first = float(values[initial].sum())
    return dict(
        first_ms=first,
        startup_over=first > start_ms,
        late=int(np.sum(gap > 1e-5)),
        worst_shortfall_ms=float(gap.max(initial=0)),
        late_after_start=int(np.sum((gap > 1e-5) & ~initial)),
        ticks=len(values),
    )


def distribution(v):
    return {str(k): round(float(np.percentile(v, k)), 3) for k in (50, 90, 95, 99, 100)}


def report(traces):
    startup = []
    first_step = []
    later_over = 0
    totals = {str(t): Counter() for t in ("prefill", 99, 250)}
    for samples, costs in traces:
        fixed = schedule(costs, samples)
        first_step.append(float(costs[0]))
        later_over += int(np.count_nonzero(np.asarray(costs[1:]) > 80))
        first = fixed["first_ms"]
        startup.append(first)
        for option, s in (("prefill", first), ("99", 99), ("250", 250)):
            stats = fixed if s == 99 else schedule(costs, samples, s)
            metrics = totals[option]
            metrics.update(
                startup_late=int(stats["startup_over"]),
                late_steps=stats["late"],
                steps=stats["ticks"],
                affected_recordings=int(stats["late"] > 0),
                affected_after_start=int(stats["late_after_start"] > 0),
                late_steps_after_start=stats["late_after_start"],
            )
            metrics["worst_shortfall_ms"] = max(
                metrics["worst_shortfall_ms"], stats["worst_shortfall_ms"]
            )
    return dict(
        look_ms=500,
        max_lead_ms=1000,
        recordings=len(startup),
        first_step_ms=distribution(first_step),
        first_steps_over_period=sum(x > 80 for x in first_step),
        later_steps_over_period=later_over,
        first_500_ms=distribution(startup),
        under100=sum(x < 100 for x in startup),
        at_most250=sum(x <= 250 for x in startup),
        settings={k: dict(v) for k, v in totals.items()},
    )


def timings(folder, rows):
    order = json.loads((folder / "inputs.json").read_text())
    if order["order"] != order_hash(rows):
        raise ValueError("Source order changed")
    n = 0
    for path in sorted(folder.glob("live-*.json")):
        meta = json.loads(path.read_text())
        source = path.with_suffix(".npy")
        if digest(source) != meta["timing"]:
            raise ValueError("Changed service times")
        times = np.load(source, allow_pickle=False)
        off = 0
        for item in meta["rows"]:
            row = rows[n]
            if row["id"] != item["id"]:
                raise ValueError("Unexpected clip order")
            size = steps(row["samples"])
            yield row["samples"], times[off : off + size]
            n += 1
            off += size
        if off != len(times):
            raise ValueError("Wrong length")
    if n != len(rows):
        raise ValueError("Incomplete service data")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "variants", nargs="+", choices=("int4", "teacher", "student", "labels", "compact")
    )
    p.add_argument(
        "--sets",
        nargs="+",
        choices=("podcasts", "calls", "interviews", "libri", "cv-adapt", "check"),
        default=("podcasts", "calls"),
    )
    args = p.parse_args()
    for name in args.variants:
        for key in args.sets:
            folder = ROOT / "replay" / name / key
            res = report(timings(folder, recordings(key)))
            res["source"] = digest(folder / "summary.json")
            write(folder / "read-ahead.json", res)
            print(
                name,
                key,
                res["first_500_ms"],
                res["under100"],
                "/",
                res["recordings"],
                "preloaded misses after start",
                res["settings"]["prefill"]["late_steps_after_start"],
            )


if __name__ == "__main__":
    main()
