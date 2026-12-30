"""Count timing opportunities from the two frozen Earlybird traces. No model or audio I/O."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
ISOLATED = ROOT / "detection/replay/earlybird/podcasts"
CONTINUOUS = ROOT / "podcasts/earlybird"
N = 3240
BLOCK, HOP, GUARD, HOLD = 20, 80, 20, 240


def isolated_times():
    """Reconstruct the serial queue at every tick, including those without an alert."""
    clocks = {}
    for path in sorted(ISOLATED.glob("live-*.json")):
        if len(clocks) == N:
            break
        shard = json.loads(path.read_bytes())
        data = path.with_suffix(".npy")
        assert hashlib.sha256(data.read_bytes()).hexdigest() == shard["timing"]
        costs = iter(np.load(data, allow_pickle=False).tolist())
        for row in shard["rows"]:
            times = {}
            finished = 0
            for index in range(len(row["cpuNS"])):
                tick = BLOCK + HOP * index
                finished = max(tick, finished) + next(costs)
                times[tick] = finished
            for t, wait in row["times"].items():
                assert abs(times[int(t)] - int(t) - wait) < 0.005
            assert row["id"] not in clocks
            clocks[row["id"]] = times
        assert next(costs, None) is None
    assert len(clocks) == N
    return clocks


def continuous_times():
    times = {}
    with (CONTINUOUS / "test-earlybird.ticks.jsonl").open() as source:
        for line in source:
            tick, dispatch_ns, cost_ns, _ = json.loads(line)
            assert tick == BLOCK + HOP * len(times)
            times[tick] = math.ceil((dispatch_ns + cost_ns) / 1e6)
    assert len(times) == 14504
    return times


def score(row, times, delay, fixed_cost=None):
    """Change timing only on matched occurrences. A new alert is hypothetical."""

    def value(field):
        return row.get("earlybird_" + field, row.get(field))

    def ready(t):
        return times[t] if fixed_cost is None else t + fixed_cost

    def editable(t):
        return max(0, BLOCK * math.ceil((ready(t) + GUARD - delay) / BLOCK))

    start, end = int(value("start")), int(value("end"))
    first = int(value("first") or start)
    out = Counter(targets=1)
    if value("first"):
        out["aligned"] = 1
        # Last tick at which the edit could still begin before the second phoneme.
        limit = first // BLOCK * BLOCK + delay - GUARD
        latest = BLOCK + (limit - BLOCK) // HOP * HOP
        while latest >= start and (latest not in times or editable(latest) > first):
            latest -= HOP
        out["available40"] = int(latest >= first + 40)

    if not value("heardMS"):
        assert value("accepted") == "False"
        out["noMatch"] = 1
        return out

    t = start + int(value("heardMS"))
    passed = editable(t) <= first and t + HOLD >= end
    if fixed_cost is None:
        assert abs(ready(t) - start - float(value("readyMS"))) < 0.005
        assert passed == (value("accepted") == "True")
    out["baseline"] = int(passed)
    out["late"] = int(editable(t) > first)
    out["endingOnly"] = int(editable(t) <= first and t + HOLD < end)

    # Never shift to a tick with zero speech from this target.
    prev = t - HOP if t - HOP > start else t
    moved = editable(prev) <= first and prev + HOLD >= end
    out["moved"] = int(moved)
    out["lostByMoving"] = int(passed and not moved)
    # The old alert can extend a provisional mute only before a gap would play.
    confirmed = editable(prev) <= first and editable(t) <= prev + HOLD and t + HOLD >= end
    out["withConfirmation"] = int(moved or confirmed)
    if (moved or confirmed) and not passed and value("first") and prev > first:
        out["eligible"] = 1
        out["eligible40"] = int(prev >= first + 40)
    return out


def study(pairs, clocks, continuous=False):
    with pairs.open(newline="") as source:
        rows = list(csv.DictReader(source))
    result = {}
    for delay in (100, 250, 500):
        for cost in (None, 20):
            total = Counter()
            for row in rows:
                if int(row["bufferMS" if continuous else "budget"]) != delay:
                    continue
                times = clocks if continuous else clocks[row["earlybird_clip"]]
                total.update(score(row, times, delay, cost))
            n = total["targets"]
            assert n == (116 if continuous else 385)
            assert n == sum(total[k] for k in ("baseline", "noMatch", "late", "endingOnly"))
            assert total["withConfirmation"] >= total["baseline"] + total["eligible"]
            for fraction in (0.25, 0.50):
                net = total["eligible"] * fraction
                total[f"scenario{int(fraction * 100)}Pct"] = round(
                    100 * (total["baseline"] + net) / n, 2
                )
            result[f"{delay}ms_{'observed' if cost is None else 'fixed20'}"] = dict(total)
    return result


def main():
    report = {
        "isolated": study(ISOLATED / f"prefix-{N}/pairs.csv", isolated_times()),
        "continuous": study(CONTINUOUS / "test-earlybird.pairs.csv", continuous_times(), True),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
