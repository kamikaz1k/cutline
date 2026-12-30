"""Verify replay receipts and compare the same words, edits and clean hours.

This report includes finished cells only. It never chooses classification rules.
All data that leave the grading folder are aggregates, without sample identifiers.
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from ..nemotune.precision import start_ms
from .fresh_score import FRESH, GRADES, MODES, trace
from .shared import BUDGETS, LIMITS, ROOT, digest, read, write

METHODS = ("staged", "rapid", "direct", "acoustic", "student")
SETS = (
    "old",
    "held",
    "other",
    "long",
    "ordinary",
    "confusable",
    "mfa",
    "carryheld",
    "carryother",
)
CONTROLS = ("ordinary", "confusable")
COUNTS = {
    "held": 22,
    "other": 77,
    "long": 22,
    "ordinary": 0,
    "confusable": 0,
    "old": 938,
    "mfa": 41,
    "carryheld": 22,
    "carryother": 77,
}
REPORT = ROOT / "phone.json"


def summarize(rows, count=20_000):
    """Ratio differences by paired source resampling. Report only defined draws.

    A long conversation can have zero targets. It still contributes to exposure
    and clean interruption rates. Sample its entire speaker pair together.
    """
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or np.any(a[:, 1] < 0):
        raise ValueError("Need numerator and nonnegative exposure per group")
    total = a.sum(axis=0)
    if not total[1]:
        return None
    present = a[:, 1] > 0
    res = dict(
        delta=float(total[0] / total[1]),
        contributing=int(present.sum()),
        balanced=float(np.mean(a[present, 0] / a[present, 1])),
    )
    if present.sum() < 2:
        return res
    loo = total - a
    res["leaveOneOut"] = [
        float(x) for x in (np.min(loo[:, 0] / loo[:, 1]), np.max(loo[:, 0] / loo[:, 1]))
    ]
    limits, valid = resample(a, count)
    res.update(interval=limits, defined=valid)
    return res


def resample(a, count):
    rng = np.random.default_rng(29122026)
    parts = []
    for k in range(0, count, 1000):
        idx = rng.integers(0, len(a), size=(min(count - k, 1000), len(a)))
        samples = a[idx].sum(1)
        samples = samples[samples[:, 1] > 0]
        parts.append(samples[:, 0] / samples[:, 1])
    values = np.concatenate(parts)
    return np.quantile(values, [0.025, 0.975]).tolist(), len(values)


def compare(left, right, controls=False, *, rates=False):
    """Positive deltas are more of the named metric for left versus right."""
    by_group = defaultdict(Counter)
    gains = losses = 0
    for l, r in zip(left, right, strict=True):
        for field in ("id", "samples", "shift", "group"):
            assert l[field] == r[field], field
        g = by_group[l["group"]]
        g["hours"] += l["samples"] / 57_600_000
        g["extras"] += len(l["extra"]) - len(r["extra"])
        g["cuts"] += len(l["cuts"]) - len(r["cuts"])
        g["outside"] += (l["outside"] - r["outside"]) / 1000
        for x, y in zip(l["words"], r["words"], strict=True):
            assert all(
                x[k] == y[k] for k in ("id", "index", "word", "a", "b", "p", "agrees")
            )
            g["n"] += 1
            for k in ("accepted", "open", "full"):
                g[k] += x[k] - y[k]
            gains += x["accepted"] > y["accepted"]
            losses += x["accepted"] < y["accepted"]
    groups = list(by_group.values())

    def diff(what, denominator="n", scale=100):
        return summarize([(g[what] * scale, g[denominator]) for g in groups])

    result = dict(groups=len(groups))
    if controls:
        assert not sum(g["n"] for g in groups)
    if controls or rates:
        result.update(
            extraPH=diff("extras", "hours", 1),
            cutsPH=diff("cuts", "hours", 1),
            outsideSecH=diff("outside", "hours", 1),
        )
    if not controls:
        assert gains - losses == sum(g["accepted"] for g in groups)
        result.update(
            gains=gains,
            losses=losses,
            onTimePP=diff("accepted"),
            audiblePP=diff("open"),
            wholePP=diff("full"),
        )
    return result


def check(meta, tag):
    path = GRADES / meta["file"]
    assert digest(path) == meta["sha"], path
    doc = read(path)
    clips, s = doc["clips"], doc["stats"]
    assert s == meta["stats"] and s["n"] == COUNTS[tag]
    assert s["recordings"] == len(clips) and len({r["id"] for r in clips}) == len(clips)
    assert s["alerts"] == sum(len(r["extra"]) for r in clips) + s["matched"]
    assert 0 <= s["full"] <= s["accepted"] <= s["n"] - s["open"]
    assert s["n"] == sum(len(r["words"]) for r in clips) and s["hours"] > 0
    assert s["extra"] == sum(len(r["extra"]) for r in clips)
    assert s["outsideMS"] >= 0
    assert s["n"] == s["annotated"]
    if tag in ("held", "other"):
        st = meta["stability"]
        assert sum(st[k] for k in ("always", "sometimes", "never")) == s["n"]
        assert st["offsets"][0] == s["accepted"]
        assert len(meta["offsets"]) == 4
    return clips


def prefix_check(clips, method, ms, mode):
    """Tighten only the first-sound allowance, leaving matching and ends fixed."""
    assert method in METHODS and ms in BUDGETS and mode in MODES
    lengths = []
    durations = []
    for row in clips:
        for w in row["words"]:
            if not w["accepted"]:
                continue
            assert w["matched"] and not w["open"]
            if mode == "app":
                reserve = 0 if method in ("staged", "acoustic") else 20
                begin = max(0, w["t"] + reserve - ms)
            else:
                begin = start_ms(w["t"], {"common": 8, "slow": 16}[mode], ms, 10)
            gap = max(0, begin - w["a"])
            assert gap <= w["p"] - w["a"] and (gap == 0) == bool(w["full"])
            # Another cut might have silenced this prefix. Measure only the
            # matched alert's start here, never claim that the audio was heard.
            lengths.append(gap)
            durations.append(w["b"] - w["a"])
    return dict(
        whole=sum(gap == 0 for gap in lengths),
        cap60=sum(gap <= 60 for gap in lengths),
        cap100=sum(gap <= 100 for gap in lengths),
        primary=len(lengths),
        halfway=sum(
            2 * gap >= length for gap, length in zip(lengths, durations, strict=True)
        ),
    )


def brief(meta, clips, ms):
    s = meta["stats"]
    group = Counter()
    per_word = defaultdict(Counter)
    for row in clips:
        group[row["group"]] += len(row["words"])
        for w in row["words"]:
            c = per_word[w["word"]]
            c.update(n=1, accepted=w["accepted"], open=w["open"], full=w["full"])
    item = dict(stats=s, largest=max(group.values()), classes=dict(per_word))
    if "raw" in meta:
        raw = meta["raw"]
        _, a, b = LIMITS[ms]
        item.update(
            raw=raw,
            hours=meta["controlHours"],
            unmatched=meta["unmatched"],
            within=raw["ordinary"] <= a and raw["confusable"] <= b,
        )
    if "stability" in meta:
        item.update(
            stability=meta["stability"], offsets=[m["extra"] for m in meta["offsets"]]
        )
    if "realigned" in meta:
        item.update(realigned=meta["realigned"])
    if "regions" in meta:
        item.update(regions=meta["regions"])
    if "change" in meta:
        item.update(change=meta["change"])
    return item


def clean_alarms(tag, available):
    """Preserve all trigger counts, including those touching padding only."""
    assert tag in CONTROLS
    totals = Counter()
    manifest = read(FRESH / f"{tag}.json")
    for row in manifest:
        assert row["shift"] == 0
        for method, results in available.items():
            t = trace(row, method, 0)
            for ms in results:
                key = method if method in ("staged", "acoustic") else ms
                totals[method, ms] += len(t["events"][key])
    return totals


def compile_report(tags=SETS, methods=METHODS):
    assert set(methods).issubset(METHODS)
    traces = {}
    summary = {}
    paired = {}
    for tag in tags:
        available = {}
        for method in methods:
            p = GRADES / f"{method}-{tag}.json"
            if not p.is_file():
                continue
            available[method] = read(p)
            traces[p.name] = digest(p)
            assert set(available[method]) == (
                {"500"} if method == "direct" else {"100", "250", "500"}
            )
        if not available:
            continue
        print(tag, ", ".join(available), flush=True)
        counts = clean_alarms(tag, available) if tag in CONTROLS else {}
        for ms in BUDGETS:
            for mode in MODES:
                label = f"{tag}-{ms}-{mode}"
                cells, series = {}, {}
                for method, results in available.items():
                    if str(ms) not in results:
                        continue
                    entry = results[str(ms)][mode]
                    series[method] = check(entry, tag)
                    cells[method] = brief(entry, series[method], ms)
                    if tag in CONTROLS:
                        raw_count = counts[method, str(ms)]
                        assert raw_count >= entry["stats"]["extra"]
                        cells[method].update(allTriggers=raw_count)
                    else:
                        prefix = prefix_check(series[method], method, ms, mode)
                        assert prefix["whole"] == entry["stats"]["full"]
                        assert prefix["primary"] == entry["stats"]["accepted"]
                        cells[method].update(prefix=prefix)
                if not cells:
                    continue
                summary[label] = cells
                pairs = {}
                for a, b in combinations(series, 2):
                    # The acoustic-only ablation is meaningful against its own parent.
                    if "acoustic" in (a, b) and "staged" not in (a, b):
                        continue
                    pairs[f"{a}-{b}"] = compare(
                        series[a], series[b], tag in CONTROLS, rates=tag == "long"
                    )
                paired[label] = pairs
    return dict(sources=traces, limits=LIMITS, cells=summary, paired=paired)


def cutoff_diagnostic():
    """Keep the frozen classifier sensitivity test out of the primary model set."""
    from pathlib import Path

    from . import cutoff, cutoff_score

    if not cutoff_score.RESULTS.exists():
        return {}
    settings = cutoff.frozen()
    result = read(cutoff_score.RESULTS)
    assert result["source"] == digest(cutoff.LOCK)
    assert result["program"] == digest(Path(cutoff_score.__file__))
    assert result["baseline"] == digest(cutoff_score.PREVIOUS)
    previous = read(cutoff_score.PREVIOUS)["results"]
    out = {}
    for ms in BUDGETS:
        key = str(ms)
        configs = settings["settings"][key]
        baseline = cutoff.original(ms)
        record = {}
        goal, ordinary, confusable = LIMITS[ms]
        for tier in ("original", "primary", "strict"):
            v = result["results"][key][tier]
            path = cutoff.DIR / f"{ms}-{tier}.json"
            assert path.name == v["file"] and digest(path) == v["sha"]
            stats = v["stats"]
            assert stats == read(path)["stats"] and stats["n"] == 938
            assert v["name"] == baseline["net"]
            if tier == "original":
                assert stats == previous[key]["direct-matched"]
                assert v["threshold"] == baseline["threshold"]
                dev = configs["primary"]["before"]
            else:
                assert v["threshold"] == configs[tier]["threshold"]
                dev = configs[tier]["after"]
            assert v["within"] == (
                stats["ordinary"] <= ordinary and stats["confusable"] <= confusable
            )
            assert v["minimum"] == (95 * goal + 99) // 100
            assert v["advances"] == (
                tier == "primary" and v["within"] and stats["accepted"] >= v["minimum"]
            )
            record[tier] = dict(
                stats=stats,
                dev=dev,
                within=v["within"],
                minimum=v["minimum"],
                gained=v["gained"],
                lost=v["lost"],
                advances=v["advances"],
            )
        out[key] = record
    return out


def main(complete=False, student=False):
    from .history import check as check_history

    report = compile_report()
    if complete:
        for method in ("staged", "rapid", "direct") + (("student",) if student else ()):
            for tag in SETS:
                for ms in (500,) if method == "direct" else BUDGETS:
                    for mode in MODES:
                        assert method in report["cells"][f"{tag}-{ms}-{mode}"]
        for name in (
            "held",
            "other",
            "ordinary",
            "confusable",
            "long",
            "mfa",
            "context",
        ):
            for method in ("staged", "rapid"):
                receipt = read(FRESH / f"{name}-{method}.json")
                assert receipt["playlist"] == digest(FRESH / f"{name}.json")
                assert receipt["binary"] == read(FRESH / "parity.json")["binary"]
    report["cutoff"] = cutoff_diagnostic()
    report["history"] = {
        tag: {
            method: check_history(tag, method, compare)
            for method in report["cells"].get(f"carry{tag}-500-app", {})
        }
        for tag in ("held", "other")
    }
    write(REPORT, report)
    print(
        len(report["sources"]),
        "verified inputs",
        len(report["cells"]),
        "comparisons",
        digest(REPORT),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--student", action="store_true")
    main(**vars(p.parse_args()))
