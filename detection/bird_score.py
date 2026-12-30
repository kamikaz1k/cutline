"""Audit the actual serial queue, then score both detectors with the same original editor."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .bird_data import BUDGETS, PILOT, WEIGHTS, manifest, progress, read
from .earlybird_corpus import NEMO, digest, verify_order, write
from .earlybird_eval import evaluate
from .earlybird_metrics import differences, targets
from .earlybird_snapshot import collect
from .first_sound import aggregate
from .mask500 import load_window
from .phone_alignment import anchors


def playback_curve(details):
    """Replay fixed alerts and endpoints at a 25 ms grid, keeping output blocks at 20 ms."""
    import math

    result = {}
    for key, series in details.items():
        words = series[250]
        counts = {}
        for ms in range(50, 501, 25):
            first = full = 0
            for w in words:
                if w["cutEnd"] is None or w["cutEnd"] < w["end"]:
                    continue
                t = w["start"] + w["heardMS"] + w["waitMS"]
                left = max(0, 20 * math.ceil((t + 20 - ms) / 20))
                full += int(left <= w["start"])
                first += int(left <= (w["first"] if w["first"] is not None else w["start"]))
            counts[ms] = {"full": full, "accepted": first}
            if ms in BUDGETS:
                for metric, value in counts[ms].items():
                    assert value == sum(w[metric] for w in series[ms])
        result[key] = counts
    return result


def exposure_curve(rows, marks, alerts, delays, fixed):
    """Keep all alerts, including collateral mutes, when tracking untouched words."""
    from collections import Counter

    from .bird_end import exposure, merged, reach

    words = [(i, r) for i, r in enumerate(rows) if r["times"]]
    result = {}
    for ms in range(50, 501, 25):
        stats = Counter()
        for i, r in words:
            cuts = merged(
                [
                    (reach(t, ms, delays[i][t]), min(t + 240, r["samples"] / 16))
                    for _, t in alerts[i]
                ]
            )
            for (a, b), p in zip(r["times"], marks[r["id"]], strict=True):
                stats.update(exposure(a, b, p if p is not None else a, cuts))
        if ms in BUDGETS:
            assert all(fixed[ms][k] == v for k, v in stats.items())
        result[ms] = {"open": stats["playOpen"], "past": stats["playBeyondMS"]}
    return result


def throughput(rows, times):
    """Report useful audio per second, charging each end-of-clip padding tick."""
    from .read_ahead import report as forecast
    from .tokens import steps

    sizes = [steps(row["samples"]) for row in rows]
    offsets = np.cumsum(sizes) - sizes
    assert len(times) == sum(sizes)
    ms = sum(row["samples"] for row in rows) / 16
    cost = float(times.sum(dtype=np.float64))
    warm = forecast(
        (row["samples"], times[first : first + size])
        for row, first, size in zip(rows, offsets, sizes, strict=True)
    )
    return {
        "sourceMS": ms,
        "serviceMS": cost,
        "sourceSpeed": ms / cost,
        "prefetch": warm,
    }


def false_rate_interval(rows, counts, kind, seed=23931):
    """A paired recording bootstrap also keeps quiet periods paired across methods."""
    from collections import defaultdict

    groups = defaultdict(lambda: np.zeros(3))
    for i, row in enumerate(rows):
        if row["kind"] == kind:
            groups[row["recording"]] += [
                counts["early"][i],
                counts["nemo"][i],
                row["samples"] / 57600000,
            ]
    if not groups:
        return {}
    data = np.stack(list(groups.values()))
    total = data.sum(axis=0)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(50):
        sample = data[rng.integers(0, len(data), size=(100, len(data)))].sum(axis=1)
        estimates.extend(((sample[:, 0] - sample[:, 1]) / sample[:, 2]).tolist())
    return {
        "recordings": len(groups),
        "alerts": total[:2].astype(int).tolist(),
        "hours": float(total[2]),
        "rateDifference": float((total[0] - total[1]) / total[2]),
        "paired95": np.percentile(estimates, [2.5, 97.5]).tolist(),
    }


def score(folder, n, publish=False, preview=False):
    from .bird_end import grade

    start = time.monotonic()
    cfg = read(WEIGHTS / "detector.json")
    assert cfg == read(folder / "detector.json")
    rows = manifest("test")
    order = verify_order(rows)
    links = anchors(rows)
    selected = rows[:n]
    lookup = {r["id"]: r for r in rows}
    ids = {r["id"] for r in selected}
    out = folder / f"prefix-{n}"
    out.mkdir(exist_ok=True)
    all_events = {}
    control_counts = {}
    report = {"n": n, "order": order, "budgets": {}, "timing": {}}
    metrics = {"final_run": cfg["run"]}
    for name, source, label in [("early", folder, "pilot"), ("nemo", NEMO, "stagedtext")]:
        raw, cost = collect(source, [label], ids, lookup)
        results, details = evaluate(selected, links, raw[label], cost, load_window())
        alignment = aggregate(selected, links, raw[label], cost, load_window())
        proc = []
        traces = {}
        recorded = []
        seen = 0
        for p in sorted(source.glob("live-*.json")):
            rec = read(p)
            assert digest(p.with_suffix(".npy")) == rec["timing"]
            assert [r["id"] for r in rec["rows"]] == [
                r["id"] for r in rows[seen : seen + len(rec["rows"])]
            ]
            if name == "early":
                recorded.extend(rec["rows"])
                for j, trace in enumerate(rec["rows"], seen):
                    traces[j] = {int(t): v for t, v in trace["active"].items()}
            seen += len(rec["rows"])
            proc.append(np.load(p.with_suffix(".npy"), allow_pickle=False))
            if seen >= n:
                break
        from .tokens import steps

        ticks = sum(steps(r["samples"]) for r in selected)
        times = np.concatenate(proc)[:ticks]
        assert len(times) == ticks
        report["timing"][name] = {
            "updates": ticks,
            "p50": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
            "p99": float(np.percentile(times, 99)),
            "mean": float(np.mean(times)),
            "over80": int((times > 80).sum()),
            **throughput(selected, times),
        }
        timing = report["timing"][name]
        if name == "nemo" and n == len(rows):
            published = read(NEMO / "read-ahead.json")
            assert all(published[k] == v for k, v in timing["prefetch"].items())
        print(name, {k: v for k, v in timing.items() if k != "prefetch"}, flush=True)
        marks = {key: [p for p, _ in a] for key, a in links.items()}
        alerts = {i: raw[label][r["id"]] for i, r in enumerate(selected)}
        control_counts[name] = [len(alerts[i]) for i in range(len(selected))]
        if name == "early" and cfg.get("profiles"):
            from .bird_presets import evaluate_profiles

            report["profiles"] = evaluate_profiles(selected, marks, recorded[:n], cfg["profiles"])
        delays = {i: cost[r["id"]] for i, r in enumerate(selected)}
        rules = {"fixed": 240, "long": 400}
        if name == "early" and "extension" in cfg:
            rules["adaptive"] = cfg["extension"]
        side = report.setdefault("endings", {})[name] = {}
        for preset, rule in rules.items():
            side[preset] = grade(selected, marks, alerts, traces, rule, times=delays)
            print(name, preset, [side[preset][ms]["accepted"] for ms in BUDGETS], flush=True)
        for delay in BUDGETS:
            item = results[delay]
            item["context"] = alignment[delay]["context_cut"]
            assert item["context"]["targets"] == item["matching"]["agreed"]["targets"]
            equal = targets(selected, links, raw[label], cost, delay, fixed=8)
            item["sensitivity"][8] = {
                k: sum(w[k] for w in equal) for k in ("full", "accepted", "byStart", "byFirst")
            }
            m, d = item["matching"], item["detector"]
            assert m["accepted"] == side["fixed"][delay]["accepted"]
            assert m["full"] == side["fixed"][delay]["full"]
            listener = side["fixed"][delay]
            assert listener["matchingBeyondMS"] == m["beyondMS"]
            assert listener["playAllowed"] >= m["accepted"]
            assert listener["playFull"] >= m["full"]
            assert listener["playBeyondMS"] <= m["beyondMS"]
            assert listener["playAudibleMS"] <= m["audibleMS"]
            for kind in ["ordinary", "confusable"]:
                assert side["fixed"][delay][kind] == item["controls"][kind]["removed"] / 16
            print(
                delay,
                m["targets"],
                m["full"],
                m["accepted"],
                m["matched"],
                d["clean_alarms"],
                round(d["clean_rate"], 2),
                d["near_alarms"],
                m["readyMS"],
                m["audibleMS"],
                flush=True,
            )
            report["budgets"].setdefault(delay, {})[name] = item
            metrics[f"final_{name}_{delay}"] = m["accepted"]
            metrics[f"final_{name}_full_{delay}"] = m["full"]
            metrics[f"final_{name}_audible_{delay}"] = m["audibleMS"]
            metrics[f"final_{name}_played_{delay}"] = listener["playBeyondMS"]
            metrics[f"final_{name}_open_{delay}"] = listener["playOpen"]
        metrics["final_n"] = m["targets"]
        metrics[f"final_{name}_matches"] = m["matched"]
        metrics[f"final_{name}_ms"] = m["readyMS"]["p50"]
        metrics[f"final_{name}_fp"] = d["clean_rate"]
        metrics[f"final_{name}_near"] = d["near_alarms"]
        metrics[f"final_{name}_compute"] = report["timing"][name]["p50"]
        metrics[f"final_{name}_speed"] = timing["sourceSpeed"]
        metrics[f"final_{name}_startup"] = timing["prefetch"]["first_500_ms"]["50"]
        if name == "early" and "profiles" in report:
            for delay in BUDGETS:
                rec = report["profiles"][f"delay{delay}_f20"]
                metrics[f"final_tuned_{delay}"] = rec["adaptive"][delay]["accepted"]
                metrics[f"final_fixed_{delay}"] = rec["fixed"][delay]["accepted"]
                metrics[f"final_tuned_full_{delay}"] = rec["adaptive"][delay]["full"]
                metrics[f"final_fixed_full_{delay}"] = rec["fixed"][delay]["full"]
                metrics[f"final_similar_{delay}"] = rec["alerts"]["confusable"]
                metrics[f"final_fp_{delay}"] = (
                    rec["alerts"]["ordinary"] / item["controls"]["ordinary"]["hours"]
                )
        report.setdefault("exposureCurve", {})[name] = exposure_curve(
            selected, marks, alerts, delays, side["fixed"]
        )
        all_events[name] = details
    curve = report["curve"] = playback_curve(all_events)
    for key, records in curve.items():
        for ms, item in records.items():
            for metric, value in (item | report["exposureCurve"][key][ms]).items():
                metrics[f"final_curve_{key}_{metric}_{ms}"] = value
    report["falseRateDifferences"] = {
        kind: false_rate_interval(selected, control_counts, kind)
        for kind in ["ordinary", "confusable"]
    }
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = None
        for ms in BUDGETS:
            a = all_events["early"][ms]
            b = all_events["nemo"][ms]
            report["budgets"][ms]["paired"] = differences(a, b)
            if ms == 250:
                common = report["budgets"][ms]["paired"]["common"]
                if common["targets"]:
                    metrics["final_shared"] = common["targets"]
                    metrics["final_delta"] = common["readyMS"]["earlybirdMinusNemotron"]["p50"]
            print(ms, report["budgets"][ms]["paired"]["accepted"])
            for left, right in zip(a, b, strict=True):
                item = dict(
                    budget=ms,
                    **{"early_" + k: v for k, v in left.items()},
                    **{"nemo_" + k: v for k, v in right.items()},
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(item))
                    writer.writeheader()
                writer.writerow(item)
    write(out / "report.json", report)
    if publish:
        assert n == len(rows)
        progress(10, n, n, start, **metrics)
    elif preview:
        from matchbox.podcast_report import publish as update

        update({"evaluation": {"pilot_" + k: v for k, v in metrics.items()}}, merge="evaluation")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=PILOT / "serial")
    parser.add_argument("--clips", type=int, default=10610)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    score(args.folder, args.clips, args.publish, args.preview)
