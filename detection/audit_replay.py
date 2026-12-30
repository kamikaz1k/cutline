"""Recompute alert timing and count excess signals without running inference again."""

import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from .confidence import bootstrap
from .corpus import ROOT, digest, write
from .field import recordings
from .replay import order_hash, stats, comparison
from .score import measure, pair
from .tokens import steps

COHORTS = ("podcasts", "calls", "interviews", "libri", "cv-adapt")
VARIANTS = ("teacher", "int4", "int8", "student", "labels", "compact")


def read(path):
    return json.loads(path.read_text())


def check_costs(row, record, costs):
    """With 80 ms arrivals any excess service time flows into the next step."""
    if len(costs) != steps(row["samples"]) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Unexpected service times")
    # Completion at t_i + duration_i + max(0, completion_{i-1} - t_i).
    cumulative = np.cumsum(costs, dtype=np.float64)
    release = 20 + 80 * np.arange(len(costs), dtype=np.float64)
    queue = cumulative + np.maximum.accumulate(release - (cumulative - costs)) - release
    times = {int(t): x for t, x in record["times"].items()}
    alerts = set()
    for seq in record["events"].values():
        previous = 0
        for c, t in seq:
            if c not in range(1, 6) or (t - 20) % 80 or t < previous or t < 20 or t > release[-1]:
                raise ValueError("Invalid event order or class")
            alerts.add(t)
            previous = t
    if alerts != times.keys():
        raise ValueError("Missing alert times")
    for t, expected in times.items():
        if not np.isfinite(expected) or abs(expected - queue[(t - 20) // 80]) > 0.1:
            raise ValueError("Recorded arrival disagrees with service times")
    return times, float(queue.max())


def records(folder, rows):
    if read(folder / "inputs.json")["order"] != order_hash(rows):
        raise ValueError("Different recorded sample")
    out = []
    times = {}
    peak = 0.0
    raw = []
    for file in sorted(folder.glob("live-*.json")):
        rec = read(file)
        path = file.with_suffix(".npy")
        if int(file.stem.split("-")[1]) != len(out) or rec["timing"] != digest(path):
            raise ValueError("Bad timing shard")
        costs = np.load(path, allow_pickle=False)
        raw.append(costs)
        off = 0
        for item in rec["rows"]:
            row = rows[len(out)]
            if item["id"] != row["id"]:
                raise ValueError("Changed audio order")
            n = steps(row["samples"])
            t, worst = check_costs(row, item, costs[off : off + n])
            times[item["id"]] = t
            out.append(item)
            peak = max(peak, worst)
            off += n
        if off != len(costs):
            raise ValueError("Extra service times")
    if len(out) != len(rows) or len(times) != len(rows):
        raise ValueError("Incomplete replay")
    return out, times, stats(np.concatenate(raw)), peak


def diagnostics(rows, alerts, times):
    counts = Counter()
    word = defaultdict(Counter)
    speakers = defaultdict(Counter)
    for row in rows:
        key = row["id"]
        events = alerts[key]
        if not row["times"]:
            if row["labels"]:
                counts["untimed_alarms"] += len(events)
            continue
        linked = pair(row, events)
        counts.update(positive_alarms=len(events), unmatched=len(events) - len(linked))
        group = speakers[row["speaker"]]
        group.update(targets=len(row["times"]), matched=len(linked))
        for i, ((on, off), w) in enumerate(zip(row["times"], row["words"], strict=True)):
            item = word[w]
            item.update(targets=1)
            if i not in linked:
                continue
            t = linked[i]
            elapsed = t + times[key][t] - on
            flush = t * 16 > row["samples"]
            item.update(
                matched=1,
                by500=int(elapsed <= 500),
                by750=int(elapsed <= 750),
                by1000=int(elapsed <= 1000),
            )
            group.update(by500=int(elapsed <= 500), by750=int(elapsed <= 750))
            counts.update(
                after_input=int(flush),
                after_input_500=int(flush and elapsed <= 500),
                by500=int(elapsed <= 500),
                by750=int(elapsed <= 750),
                before_end=int(elapsed <= off - on),
            )
    result = dict(counts)
    if speakers:
        groups = list(speakers.values())
        biggest = max(groups, key=lambda g: g["targets"])
        rest = sum(g["targets"] for g in groups) - biggest["targets"]
        result.update(
            positive_groups=len(groups),
            largest_group=dict(biggest),
            macro500=float(np.mean([g["by500"] / g["targets"] for g in groups])),
            without_largest500=(counts["by500"] - biggest["by500"]) / rest if rest else None,
        )
    result["words"] = dict(word)
    return result


def run(variant, cohort):
    folder = ROOT / "replay" / variant / cohort
    summary = read(folder / "summary.json")
    rows = recordings(cohort)
    items, times, cost, peak = records(folder, rows)
    if any(summary[k] != v for k, v in cost.items()):
        raise ValueError("Aggregate timing mismatch")
    detail = {}
    tables = {}
    for mode, policy in summary["policies"].items():
        events = {r["id"]: r["events"][mode] for r in items}
        actual = measure(rows, events, compute=times)
        for k, expected in policy["observed"].items():
            if actual[k] != expected:
                raise ValueError(f"Different outcome for {mode} {k}")
        audit = diagnostics(rows, events, times)
        for k in ("by500", "by750", "before_end"):
            if audit.get(k, 0) != actual[k]:
                raise ValueError("Timing audit failed")
        for k in ("by500", "by750", "by1000"):
            if sum(w.get(k, 0) for w in audit["words"].values()) != actual[k]:
                raise ValueError("Inconsistent word counts")
        if cohort == "podcasts":
            if variant.startswith("int"):
                source = ROOT / f"compressed-{variant[3:]}-test" / (mode + ".json")
                if source.is_file():
                    audit["compressed_batch_comparison"] = compare_cached(
                        rows, events, read(source)
                    )
            else:
                expected = comparison(rows, events, mode, "test")
                if json.loads(json.dumps(expected)) != policy["comparison"]:
                    raise ValueError("Inconsistent paired replay")
            tables[mode] = actual
        detail[mode] = audit
    full = dict(
        source=digest(folder / "summary.json"), maximum_compute_and_backlog_ms=peak, policies=detail
    )
    write(folder / "audit.json", full)
    print(
        variant,
        cohort,
        "verified",
        summary["steps"],
        "steps",
        len(detail),
        "policies",
        round(peak, 2),
        "ms worst",
        flush=True,
    )
    return tables


def compare_cached(rows, events, reference):
    identical = classes = 0
    if events.keys() != reference.keys():
        raise ValueError("Mismatched compressed batch")
    for row in rows:
        a = events[row["id"]]
        b = reference[row["id"]]
        identical += a == b
        classes += [c for c, t in a] == [c for c, t in b]
    return dict(clips=len(rows), identical=identical, same_classes=classes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variants", nargs="+", choices=VARIANTS)
    p.add_argument("--sets", nargs="+", choices=COHORTS, default=COHORTS)
    args = p.parse_args()
    tables = {}
    for variant in args.variants:
        for cohort in args.sets:
            metrics = run(variant, cohort)
            if cohort == "podcasts":
                for mode, data in metrics.items():
                    name = variant + "_" + mode if variant.startswith("int") else mode
                    tables[name] = data
    if tables:
        tables["matchbox"] = read(ROOT / "score-matchbox-test.json")
        dest = ROOT / ("live-paired-" + "-".join(args.variants) + ".json")
        write(dest, bootstrap(tables))


if __name__ == "__main__":
    main()
