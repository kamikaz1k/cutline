"""Offline grading of the complete 10,610-clip paired podcast experiment.

Run from the project root in the existing evaluation environment. No model
inference. Only sealed observations and queue times enter the player.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .audit_replay import records
from .earlybird_corpus import MANIFEST, NEMO, TARGET, digest, manifest, write
from .earlybird_metrics import BUDGETS, differences, summarize, targets
from .earlybird_stream import Alerts, verify
from .first_sound import aggregate, cut
from .mask500 import load_window
from .phone_alignment import FILE, anchors
from .score import measure
from .tokens import steps


def read(path):
    return json.loads(path.read_bytes())


def earlybird_outputs(folder, rows):
    """Independently verify every sparse hypothesis and recorded service time."""
    info = read(folder / "inputs.json")
    assert info["weights"] == verify() and info["manifest"] == digest(MANIFEST)
    assert info["adapter"] == digest(Path(__file__).with_name("earlybird_stream.py"))
    assert info["runner"] == digest(Path(__file__).with_name("earlybird_corpus.py"))
    original, charges, stats, peak = records(folder, rows)
    statistics = dict(stats, peakQueuedMS=peak)
    names = {"earlybird": 0.0, "confidence50": 0.5, "confidence90": 0.9}
    variants = {name: {} for name in names}
    cpu = []
    for r, saved in zip(rows, original, strict=True):
        key = r["id"]
        assert saved["id"] == key
        costs = saved["cpuNS"]
        assert len(costs) == steps(r["samples"]) and min(costs) >= 0
        cpu.extend(costs)
        for name, confidence in names.items():
            rule = Alerts(confidence)
            events = []
            last = -1
            for tick, updates in saved["evidence"]:
                assert last < tick and (tick - 20) % 80 == 0
                last = tick
                assert not any(g for _, _, g in updates)
                events.extend([[label, tick] for label, _, _ in rule.push(updates, tick)])
            variants[name][key] = events
        assert variants["earlybird"][key] == saved["events"]["earlybird"]
    statistics["meanMainThreadMS"] = float(np.mean(cpu) / 1e6)
    statistics["medianMainThreadMS"] = float(np.median(cpu) / 1e6)
    statistics["meanWallMS"] = stats["rtf"] * 80
    # Confidence cutoffs can move an event to a tick with no original alert.
    # Recover the wait at each such tick from the stored service series.
    for path in sorted(folder.glob("live-*.json")):
        shard = read(path)
        assert digest(folder / "inputs.json") == shard["inputs"]
        service = np.load(path.with_suffix(".npy"), allow_pickle=False)
        off = 0
        for i, item in enumerate(shard["rows"], int(path.stem.split("-")[1])):
            n = steps(rows[i]["samples"])
            key = item["id"]
            assert key == rows[i]["id"]
            needed = {t for mode in variants.values() for _, t in mode[key]} - charges[key].keys()
            if needed:
                lag = 0
                for j, val in enumerate(service[off : off + n]):
                    lag = max(0, lag - 80_000_000) + round(float(val) * 1e6)
                    t = 20 + 80 * j
                    if t in needed:
                        charges[key][t] = lag / 1e6
            off += n
        assert off == len(service)
    return variants, charges, statistics


def reference(rows):
    rec, charges, stats, peak = records(NEMO, rows)
    outputs = {r["id"]: r["events"]["stagedtext"] for r in rec}
    spelling = {r["id"]: r["events"]["nemo80fast"] for r in rec}
    original = read(NEMO / "summary.json")
    assert all(original[k] == v for k, v in stats.items())
    assert (
        measure(rows, outputs, compute=charges, detail=False)
        == original["policies"]["stagedtext"]["observed"]
    )
    assert (
        measure(rows, spelling, compute=charges, detail=False)
        == original["policies"]["nemo80fast"]["observed"]
    )
    return outputs, spelling, charges, dict(stats, peakQueuedMS=peak, meanWallMS=stats["rtf"] * 80)


def union_length(ranges):
    total = 0
    last = 0
    for a, b in sorted(ranges):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return total


def controls(rows, events, charges, window, delay):
    result = {
        kind: Counter(clips=0, samples=0, alerts=0, touched=0, removed=0)
        for kind in ("ordinary", "confusable")
    }
    for r in rows:
        if r["kind"] not in result:
            continue
        key = r["id"]
        cuts = [cut(window, delay, t, charges[key][t], r["samples"]) for _, t in events[key]]
        length = union_length(x for x in cuts if x)
        result[r["kind"]].update(
            clips=1, samples=r["samples"], alerts=len(cuts), touched=int(length > 0), removed=length
        )
    for c in result.values():
        c["hours"] = c["samples"] / 57_600_000
        c["secondsRemoved"] = c["removed"] / 16000
        c["falsePerHour"] = c["alerts"] / c["hours"] if c["hours"] else None
        c["secondsPerHour"] = c["secondsRemoved"] / c["hours"] if c["hours"] else None
    return result


def evaluate(rows, links, events, charges, window, common_cost=True):
    alert_metrics = measure(rows, events, compute=charges, detail=False)
    gold = aggregate(rows, links, events, charges, window)
    results, paired = {}, {}
    for delay in BUDGETS:
        items = targets(rows, links, events, charges, delay)
        sums = summarize(items)
        checks = gold[delay]["all"]
        assert all(
            checks[k] == sums[k]
            for k in ["targets", "aligned", "full", "accepted", "minus40", "plus40"]
        )
        assert sums["matched"] == alert_metrics["timed_hits"]
        assert sums["agreed"]["accepted"] == gold[delay]["consistent"]["accepted"]
        assert sums["byFirst"] == checks["ideal"]
        clean = controls(rows, events, charges, window, delay)
        assert clean["ordinary"]["alerts"] == alert_metrics["clean_alarms"]
        assert clean["confusable"]["alerts"] == alert_metrics["near_alarms"]
        out = {"matching": sums, "detector": alert_metrics, "controls": clean}
        if common_cost:
            out["sensitivity"] = {}
            for fixed in [0, 20]:
                x = targets(rows, links, events, charges, delay, fixed=fixed)
                out["sensitivity"][fixed] = {
                    k: sum(i[k] for i in x) for k in ("full", "accepted", "byStart", "byFirst")
                }
        results[delay] = out
        paired[delay] = items
    return results, paired


def compare(folder, baseline_only=False):
    rows, order = manifest()
    links = anchors(rows)
    window = load_window()
    assert (window.block, window.guard, window.backward, window.forward) == (20, 20, 500, 240)
    outputs, spelling, charges, speed = reference(rows)
    baseline, details = evaluate(rows, links, outputs, charges, window)
    text, text_details = evaluate(rows, links, spelling, charges, window)
    prior = read(MANIFEST.parent / "first-sound.json")
    assert prior["anchors"] == digest(FILE)
    for ms, result in baseline.items():
        expected = prior["variants"]["int4"]["policies"]["stagedtext"][str(ms)]["all"]
        assert all(
            expected[k] == result["matching"][k]
            for k in ("targets", "full", "accepted", "minus40", "plus40")
        )
        pure = prior["variants"]["int4"]["policies"]["nemo80fast"][str(ms)]["all"]
        assert all(
            pure[k] == text[ms]["matching"][k]
            for k in ("targets", "full", "accepted", "minus40", "plus40")
        )
        print(
            ms,
            "nemotron",
            expected["full"],
            expected["accepted"],
            "of",
            expected["targets"],
            flush=True,
        )
        print(ms, "nemotronText", pure["full"], pure["accepted"], "of", pure["targets"], flush=True)
    if baseline_only:
        return
    variants, costs, timing = earlybird_outputs(folder, rows)
    report = {
        "order": order,
        "manifest": digest(MANIFEST),
        "anchors": digest(FILE),
        "clips": len(rows),
        "performance": {"nemotron": speed, "earlybird": timing},
        "budgets": {
            ms: {"methods": {"nemotron": baseline[ms], "nemotronText": text[ms]}} for ms in BUDGETS
        },
    }
    for name, events in variants.items():
        result, pairs = evaluate(
            rows, links, events, costs, window, common_cost=name == "earlybird"
        )
        for ms in BUDGETS:
            report["budgets"][ms]["methods"][name] = result[ms]
            m = result[ms]["matching"]
            d = result[ms]["detector"]
            print(
                ms,
                name,
                m["full"],
                m["accepted"],
                "of",
                m["targets"],
                "matched",
                m["matched"],
                "p50/p95",
                m["readyMS"],
                "ordinary",
                d["clean_alarms"],
                "similar",
                d["near_alarms"],
                flush=True,
            )
            if name == "earlybird":
                report["budgets"][ms]["paired"] = differences(pairs[ms], details[ms])
                report["budgets"][ms]["pairedText"] = differences(pairs[ms], text_details[ms])
        if name != "earlybird":
            continue
        with (folder / "pairs.csv").open("w", newline="") as fp:
            writer = None
            for ms in BUDGETS:
                for a, b, c in zip(pairs[ms], details[ms], text_details[ms], strict=True):
                    shared = (
                        "recording",
                        "clip",
                        "word",
                        "label",
                        "start",
                        "end",
                        "first",
                        "agrees",
                    )
                    data = dict(bufferMS=ms, **{k: a[k] for k in shared})
                    for model, r in [("earlybird", a), ("nemotron", b), ("nemotronText", c)]:
                        data.update({model + "_" + k: v for k, v in r.items() if k not in shared})
                    if writer is None:
                        writer = csv.DictWriter(fp, fieldnames=list(data))
                        writer.writeheader()
                    writer.writerow(data)
    write(folder / "report.json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", type=Path, default=TARGET)
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()
    compare(args.directory, args.baseline_only)
