"""Post-lock listening diagnostic using existing traces. No new model or rule selection.

Combine every rendered cut from two saved runs, keeping each one's recorded cost.
This is deliberately a player-only comparison. It does not simulate contention
between recognizers, nor does it grant the detector credit for chance overlaps.
"""

from collections import Counter, defaultdict

import numpy as np

from .bird_data import BUDGETS, PILOT, manifest, read
from .bird_end import exposure, merged, reach
from .earlybird_corpus import NEMO, TARGET, verify_order, write
from .earlybird_snapshot import collect
from .phone_alignment import anchors

SERIAL = PILOT / "serial"


def opening(words, spans, base):
    """Break down an originally untouched word into three exclusive playback outcomes."""
    result = Counter()
    for a, b, first in words:
        x = exposure(a, b, first, spans)
        result.update(x)
        result["n"] += 1
        previous = exposure(a, b, first, base)
        if previous["playOpen"]:
            if x["playAllowed"]:
                result["saved"] += 1
            elif x["playOpen"]:
                result["unchanged"] += 1
            else:
                result["partly"] += 1
    return result


def outputs(row, detector, ms):
    events, waits = detector
    key = row["id"]
    return merged(
        [(reach(t, ms, waits[key][t]), min(t + 240, row["samples"] / 16)) for _, t in events[key]]
    )


def simulate(rows, marks, signals, ms):
    methods = list(signals) + ["early+" + k for k in signals if k != "early"]
    stats = {
        name: Counter(
            dict.fromkeys(
                [
                    "ordinaryMS",
                    "ordinaryCuts",
                    "confusableMS",
                    "confusableCuts",
                    "saved",
                    "partly",
                    "unchanged",
                ],
                0,
            )
        )
        for name in methods
    }
    grouped = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    for r in rows:
        cuts = {key: outputs(r, value, ms) for key, value in signals.items()}
        base = cuts["early"]
        items = [
            (a, b, mark if mark is not None else a)
            for (a, b), (mark, _) in zip(r["times"], marks.get(r["id"], []), strict=True)
        ]
        # Pair by individual word and keep all of a recording’s words together.
        for a, b, first in items:
            result = [exposure(a, b, first, cuts[k]) for k in ("early", "nemo")]
            left, right = result
            grouped[r["recording"]] += [
                left["playOpen"] - right["playOpen"],
                left["playBeyondMS"] - right["playBeyondMS"],
                left["playAudibleMS"] - right["playAudibleMS"],
                1,
            ]
        for name in methods:
            intervals = cuts[name] if name in cuts else merged(base + cuts[name.split("+")[1]])
            bucket = stats[name]
            if r["kind"] in ("ordinary", "confusable"):
                bucket[r["kind"] + "Cuts"] += len(intervals)
                bucket[r["kind"] + "MS"] += sum(b - a for a, b in intervals)
            elif items:
                bucket.update(opening(items, intervals, base))
    for group in stats.values():
        assert group["saved"] + group["partly"] + group["unchanged"] == stats["early"]["playOpen"]
        assert group["n"] == stats["early"]["n"]
    return stats, paired_playback(list(grouped.values()))


def paired_playback(groups, draws=5000):
    """Change in fully audible rate and audible time per marked word."""
    data = np.asarray(groups, dtype=np.float64)
    assert data.ndim == 2 and data.shape[1] == 4 and np.all(data[:, 3] > 0)
    rng = np.random.default_rng(46132)
    samples = []
    for begin in range(0, draws, 100):
        ix = rng.integers(0, len(data), size=(min(100, draws - begin), len(data)))
        batch = data[ix].sum(axis=1)
        samples.append(batch[:, :3] / batch[:, 3:])
    total = data.sum(axis=0)
    units = np.array([100.0, 1.0, 1.0])
    point = units * total[:3] / total[3]
    bounds = np.percentile(np.concatenate(samples) * units, [2.5, 97.5], axis=0)
    return {
        "targets": int(total[3]),
        "recordings": len(data),
        **{
            k: {"delta": float(point[i]), "paired95": bounds[:, i].tolist()}
            for i, k in enumerate(["openPoints", "pastFirstMS", "audibleMS"])
        },
    }


def diagnose(n):
    assert n in (3240, 10610)
    full = manifest("test")
    rows = full[:n]
    ids = {r["id"] for r in rows}
    # A Nemotron timing shard can straddle the exact 3,240-clip cutoff.
    lookup = {r["id"]: r for r in full}
    phones = anchors(full)
    directory = SERIAL / f"prefix-{n}"
    report = read(directory / "report.json")
    assert report["order"] == verify_order(full)
    sources = [("early", SERIAL, "pilot"), ("nemo", NEMO, "stagedtext")]
    if n == 3240:
        sources.append(("stock", TARGET, "earlybird"))
    data = {}
    for name, path, label in sources:
        alerts, delays = collect(path, [label], ids, lookup)
        data[name] = (alerts[label], delays)
    out = {"n": n, "order": report["order"], "outcomes": {}, "paired": {}}
    for ms in BUDGETS:
        entry, paired = simulate(rows, phones, data, ms)
        out["paired"][ms] = paired
        assert (
            paired["targets"] == entry["early"]["n"]
            and paired["recordings"]
            == report["budgets"][str(ms)]["paired"]["accepted"]["recordings"]
        )
        for k, field, scale in [
            ("openPoints", "playOpen", 100.0),
            ("pastFirstMS", "playBeyondMS", 1.0),
            ("audibleMS", "playAudibleMS", 1.0),
        ]:
            expected = scale * (entry["early"][field] - entry["nemo"][field]) / paired["targets"]
            assert abs(paired[k]["delta"] - expected) < 1e-6
        for key, counts in entry.items():
            if "+" in key:
                other = entry[key.split("+")[1]]
                assert counts["playBeyondMS"] <= min(
                    entry["early"]["playBeyondMS"], other["playBeyondMS"]
                )
                assert counts["playAllowed"] >= max(
                    entry["early"]["playAllowed"], other["playAllowed"]
                )
                assert counts["ordinaryMS"] >= max(
                    entry["early"]["ordinaryMS"], other["ordinaryMS"]
                )
                continue
            if key == "stock":
                measured = read(TARGET / "prefix-3240/report.json")["budgets"][str(ms)]["methods"][
                    "earlybird"
                ]
            else:
                baseline = report["endings"][key]["fixed"][str(ms)]
                assert all(counts[k] == baseline[k] for k in counts if k.startswith("play"))
                measured = report["budgets"][str(ms)][key]
            for group in ("ordinary", "confusable"):
                assert counts[group + "MS"] * 16 == measured["controls"][group]["removed"]
            assert counts["playAllowed"] >= measured["matching"]["accepted"]
        out["outcomes"][ms] = entry
        print(
            ms,
            [
                (k, r["playOpen"], r["saved"], r["playAllowed"], r["ordinaryCuts"])
                for k, r in entry.items()
            ],
        )
    write(directory / "recovery.json", out)
    return out


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        diagnose(int(arg))
