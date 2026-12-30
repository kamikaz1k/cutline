"""Post-lock comparison with the planning estimate and available speech before each deadline."""

import csv
from collections import Counter

import numpy as np

from scripts.earlybird_timing_scenarios import isolated_times, score

from .bird_data import BUDGETS, PILOT, manifest, read
from .bird_end import endpoint, reach
from .earlybird_corpus import TARGET, digest, write
from .phone_alignment import anchors
from .score import pair
from .tokens import steps

SERIAL = PILOT / "serial"


def last_observation(first, end, ms, ticks, ready):
    """Latest sample observed before losing the first phoneme deadline.

    Output is signed observed time past the first transition. When the latest
    decision is after the word ends, count target speech only up to the end.
    """
    limit = (first // 20) * 20 + ms - 20
    index = int(np.searchsorted(ready, limit, side="right")) - 1
    t = 0 if index < 0 else int(ticks[index])
    return min(t, end) - first


def available(n, rows, links, report):
    """Use the measured Earlybird queue even when a decision produced no alert."""
    results = {ms: [] for ms in BUDGETS}
    records = {}
    for offset in range(0, n, 30):
        p = SERIAL / f"live-{offset:05d}.json"
        shard = read(p)
        assert shard["timing"] == digest(p.with_suffix(".npy"))
        assert shard["order"] == report["order"]
        costs = np.load(p.with_suffix(".npy"), allow_pickle=False)
        k = 0
        for i, entry in enumerate(shard["rows"], offset):
            row = rows[i]
            assert row["id"] == entry["id"]
            length = steps(row["samples"])
            service = costs[k : k + length].astype(np.float64)
            k += length
            if not row["times"]:
                continue
            records[entry["id"]] = entry
            ticks = 20 + 80 * np.arange(length)
            ready = np.empty(length)
            previous = 0
            for j, tick in enumerate(ticks):
                previous = ready[j] = max(tick, previous) + service[j]
            assert (np.diff(ready) >= 0).all()
            for tick, wait in entry["times"].items():
                assert abs(ready[(int(tick) - 20) // 80] - int(tick) - wait) < 1e-3
            for (_, end), (first, _) in zip(row["times"], links[row["id"]], strict=True):
                if first is not None:
                    for ms in BUDGETS:
                        results[ms].append(last_observation(first, end, ms, ticks, ready))
        assert k == len(costs)
    out = {}
    for ms, arr in results.items():
        values = np.array(arr)
        assert len(arr) == report["budgets"][str(ms)]["early"]["matching"]["aligned"]
        out[ms] = {
            "aligned": len(arr),
            "none": int((values <= 0).sum()),
            "atLeast20": int((values >= 20).sum()),
            "atLeast40": int((values >= 40).sum()),
            "p50": float(np.median(values.clip(min=0))),
            "p90": float(np.percentile(values.clip(min=0), 90)),
        }
    return out, records


def decisions(row, entry, links, profile, ms):
    raw = entry["profiles"][f"delay{ms}_f20"]
    mapping = pair(row, raw["signals"])
    outcome = []
    for j, ((a, b), (first, _)) in enumerate(zip(row["times"], links, strict=True)):
        if j not in mapping:
            outcome.append(False)
            continue
        t = mapping[j]
        wait = raw["costs"][str(t)]
        end = endpoint(t, ms, wait, raw["trace"][str(t)], profile["extension"])
        outcome.append(reach(t, ms, wait) <= (first if first is not None else a) and end >= b)
    return outcome


def planning(rows, links, records, report):
    cfg = read(SERIAL / "detector.json")
    clocks = isolated_times()
    with (TARGET / "prefix-3240/pairs.csv").open(newline="") as f:
        stock = list(csv.DictReader(f))
    with (SERIAL / "prefix-3240/pairs.csv").open(newline="") as f:
        trial = list(csv.DictReader(f))
    results = {}
    for ms in (100, 250):
        counters = {"common": Counter(), "adaptive": Counter()}
        delays = cfg["profiles"][f"delay{ms}_f20"]
        computed = [
            (row["id"], hit)
            for row in rows
            if row["times"]
            for hit in decisions(row, records[row["id"]], links[row["id"]], delays, ms)
        ]
        for baseline, current, (clip, adaptive) in zip(
            (r for r in stock if int(r["budget"]) == ms),
            (r for r in trial if int(r["budget"]) == ms),
            computed,
            strict=True,
        ):
            assert clip == current["early_clip"]
            for k in ("recording", "clip", "label", "word", "start", "end", "first"):
                assert baseline[f"earlybird_{k}"] == current[f"early_{k}"]
            scenario = score(baseline, clocks[clip], ms)
            old = bool(scenario["baseline"])
            possible = bool(scenario["eligible"])
            for name, hit in [
                ("common", current["early_accepted"] == "True"),
                ("adaptive", adaptive),
            ]:
                c = counters[name]
                c["old"] += int(old)
                c["possible"] += int(possible)
                c["retained"] += int(old and hit)
                c["lost"] += int(old and not hit)
                c["predictedWins"] += int(possible and hit)
                c["otherWins"] += int(not possible and not old and hit)
                c["new"] += int(hit)
        totals = report["budgets"][str(ms)]["early"]["matching"]
        assert counters["common"]["new"] == totals["accepted"]
        assert (
            counters["adaptive"]["new"]
            == report["profiles"][f"delay{ms}_f20"]["adaptive"][str(ms)]["accepted"]
        )
        for c in counters.values():
            assert c["new"] == c["old"] + c["predictedWins"] + c["otherWins"] - c["lost"]
            assert (c["old"], c["possible"]) == ({100: (32, 60), 250: (176, 76)}[ms])
        results[ms] = counters
    return results


def compare(n):
    assert n in (3240, 10610)
    all_rows = manifest("test")
    links = anchors(all_rows)
    rows = all_rows[:n]
    dest = SERIAL / f"prefix-{n}"
    report = read(dest / "report.json")
    assert report["n"] == n
    evidence, records = available(n, rows, links, report)
    data = {"n": n, "order": report["order"], "evidence": evidence}
    if n == 3240:
        data["planning"] = planning(rows, links, records, report)
    print(data)
    write(dest / "opportunity.json", data)


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        compare(int(arg))
