"""One alert accounting path for all systems, with separate detection and listening metrics."""

from collections import Counter

import numpy as np

from ..bird_data import phones
from ..bird_end import active_trace, endpoint, exposure, grade, merged, reach
from ..bird_io import digest, read
from ..earlybird_corpus import NEMO, verify_order
from ..score import pair
from .common import BUDGETS, PILOT, PRIMARY
from .observations import clocks, inputs, verify


def pending(costs, lengths):
    """Actual serial work and any queue from the previous 80 ms update."""
    waits = np.empty_like(costs, dtype=np.float64)
    j = 0
    for n in lengths:
        sl = slice(j, j + n)
        costs_i = costs[sl]
        cumulative = np.cumsum(costs_i, dtype=np.float64)
        release = 20 + 80 * np.arange(n, dtype=np.float64)
        waits[sl] = cumulative + np.maximum.accumulate(release - (cumulative - costs_i)) - release
        j += n
    assert j == len(costs)
    return waits


def adaptive(ms):
    return read(PRIMARY)["profiles"][f"delay{ms}_f20"]


class Corpus:
    def __init__(self, split):
        self.split = split
        self.rows = inputs(split)
        self.marks = phones(split, self.rows)
        self.lens, self.off = clocks(self.rows)
        self.data = verify(split, self.rows)
        self.m = self.data["m"]
        self.owners = np.repeat(np.arange(len(self.rows), dtype=np.int32), self.lens)
        assert len(self.owners) == len(self.m)
        self.kind = np.asarray(
            [("ordinary", "confusable", "target").index(r["kind"]) for r in self.rows], np.int8
        )
        self.words = {}
        for i, r in enumerate(self.rows):
            if r["times"]:
                self.words[i] = [
                    (c, a, b, p if p is not None else a)
                    for c, (a, b), p in zip(
                        r["labels"], r["times"], self.marks[r["id"]], strict=True
                    )
                ]
        self.hours = {
            kind: sum(r["samples"] for r in self.rows if r["kind"] == kind) / 57600000
            for kind in ("ordinary", "confusable")
        }
        if split == "test":
            self._test()
        else:
            lookup = {r["id"]: r["early"] for r in read(PILOT.parent / "stagedtext-dev.json")}
            self.nemo = {i: lookup[r["id"]] for i, r in enumerate(self.rows) if lookup[r["id"]]}

    def _test(self):
        from ..earlybird_snapshot import collect

        lookup = {r["id"]: r for r in self.rows}
        nemo, times = collect(NEMO, ["stagedtext"], set(lookup), lookup)
        self.nemo = {
            i: nemo["stagedtext"][r["id"]]
            for i, r in enumerate(self.rows)
            if nemo["stagedtext"][r["id"]]
        }
        self.nemo_times = {i: times[r["id"]] for i, r in enumerate(self.rows)}
        arrays = []
        self.original = {ms: {} for ms in BUDGETS}
        order = verify_order(self.rows)
        for i in range(0, len(self.rows), 30):
            f = PILOT / "serial" / f"live-{i:05d}.json"
            block = read(f)
            assert block["timing"] == digest(f.with_suffix(".npy")) and block["order"] == order
            arrays.append(np.load(f.with_suffix(".npy"), allow_pickle=False))
            assert len(arrays[-1]) == sum(self.lens[i : i + 30])
            for j, r in enumerate(block["rows"], i):
                assert self.rows[j]["id"] == r["id"]
                for ms in BUDGETS:
                    out = r["profiles"][f"delay{ms}_f20"]
                    if out["signals"]:
                        self.original[ms][j] = out["signals"]
        self.costs = np.concatenate(arrays)
        self.waits = pending(self.costs, self.lens)
        self.published = read(PILOT / "serial" / f"prefix-{len(self.rows)}" / "report.json")

    def playback(self, events, ms, extension, waits=8.0, details=False, check=False):
        """Only truth-based operations happen here, downstream of all decisions."""
        by_word = []
        by_clip = []
        stats = Counter(
            dict.fromkeys(
                [
                    "n",
                    "accepted",
                    "full",
                    "ordinary",
                    "confusable",
                    "matched",
                    "open",
                    "usable",
                    "totalMS",
                    "pastMS",
                    "activeMS",
                    "audibleMS",
                    "extraMS",
                    "ordinaryMS",
                    "confusableMS",
                    "unmatched",
                    "positive",
                    "playedFull",
                    "untimed",
                    "exposed",
                    "matchedLate",
                    "matchedShort",
                    "ordinaryCuts",
                    "confusableCuts",
                ],
                0,
            )
        )
        traces = {}
        times = {}
        latencies = []
        for i in sorted(set(self.words) | events.keys()):
            row = self.rows[i]
            label = row["kind"]
            signals = events.get(i, [])
            stop = row["samples"] / 16
            offset = self.off[i]
            block = slice(offset, offset + self.lens[i])
            if isinstance(waits, dict):
                observed = {t: float(waits[i][t]) for _, t in signals}
                later = None
            elif np.isscalar(waits):
                later = None
                observed = {t: float(waits) for _, t in signals}
            else:
                later = waits[block]
                observed = {t: float(later[(t - 20) // 80]) for _, t in signals}
            if isinstance(extension, int):
                trace = {}
            else:
                trace = active_trace(signals, self.m[block], waits=later)
            if check:
                times[i] = observed
                traces[i] = trace
            spans = {
                t: (
                    reach(t, ms, observed[t]),
                    min(stop, endpoint(t, ms, observed[t], trace.get(t, []), extension)),
                )
                for _, t in signals
            }
            edits = merged(spans.values())
            removed = sum(end - start for start, end in edits)
            extra = 0.0
            if label in ("ordinary", "confusable"):
                stats[label] += len(signals)
                stats[label + "Cuts"] += len(edits)
                stats[label + "MS"] += removed
            elif i in self.words:
                stats["positive"] += len(signals)
                paired = pair(row, signals)
                stats["matched"] += len(paired)
                stats["unmatched"] += len(signals) - len(paired)
                overlap = sum(
                    max(0, min(b, v) - max(a, u)) for a, b in edits for u, v in merged(row["times"])
                )
                extra = removed - overlap
                stats["extraMS"] += extra
                for k, (c, a, b, p) in enumerate(self.words[i]):
                    t = paired.get(k)
                    left, right = spans.get(t, (0, 0))
                    full = int(left <= a and right >= b)
                    ok = int(left <= p and right >= b)
                    hearing = exposure(a, b, p, edits)
                    stats["n"] += 1
                    stats["accepted"] += ok
                    stats["full"] += full
                    stats["open"] += hearing["playOpen"]
                    stats["playedFull"] += hearing["playFull"]
                    stats["usable"] += hearing["playAllowed"]
                    stats["totalMS"] += b - a
                    stats["audibleMS"] += hearing["playAudibleMS"]
                    stats["pastMS"] += hearing["playBeyondMS"]
                    stats["activeMS"] += b - p
                    stats["exposed"] += int(hearing["playBeyondMS"] > 0)
                    stats["matchedLate"] += int(t is not None and left > p)
                    stats["matchedShort"] += int(t is not None and left <= p and right < b)
                    latency = None if t is None else t + observed[t] - a
                    if latency is not None:
                        latencies.append(latency)
                    if details:
                        by_word.append(
                            {
                                "clip": i,
                                "index": k,
                                "label": c,
                                "word": row["words"][k],
                                "a": a,
                                "b": b,
                                "p": p,
                                "t": t,
                                "latency": latency,
                                "full": full,
                                "accepted": ok,
                                "matched": int(t is not None),
                                "matchedOverlap": int(left < b and right > a),
                                "open": hearing["playOpen"],
                                "pastMS": hearing["playBeyondMS"],
                                "audibleMS": hearing["playAudibleMS"],
                                "usable": hearing["playAllowed"],
                                "playedFull": hearing["playFull"],
                            }
                        )
            else:
                stats["untimed"] += len(signals)
            if details and signals:
                by_clip.append(
                    {
                        "clip": i,
                        "alerts": len(signals),
                        "edits": edits,
                        "removed": removed,
                        "extra": extra,
                        "signals": signals,
                    }
                )
        if check:
            checkrow = grade(
                self.rows,
                self.marks,
                events,
                traces,
                extension,
                cost=8 if not np.isscalar(waits) else waits,
                times=times,
            )[ms]
            for key, val in (
                ("accepted", "accepted"),
                ("full", "full"),
                ("open", "playOpen"),
                ("playedFull", "playFull"),
                ("pastMS", "playBeyondMS"),
                ("audibleMS", "playAudibleMS"),
                ("usable", "playAllowed"),
                ("ordinaryMS", "ordinary"),
                ("confusableMS", "confusable"),
                ("extraMS", "extra"),
            ):
                assert stats[key] == checkrow[val], (key, stats[key], checkrow[val])
        stats["misses"] = stats["n"] - stats["matched"]
        stats["fails"] = stats["n"] - stats["accepted"]
        assert stats["fails"] == stats["misses"] + stats["matchedLate"] + stats["matchedShort"]
        for kind, hours in self.hours.items():
            stats[kind + "PH"] = stats[kind] / hours
        if latencies:
            stats["p50"] = float(np.median(latencies))
            stats["p95"] = float(np.percentile(latencies, 95))
        return {"stats": dict(stats), "words": by_word, "clips": by_clip}

    def baseline(self, name, ms, common=False):
        if name == "nemotron":
            signals = self.nemo
            rule = 240
            waits = 8.0 if common or self.split == "dev" else self.nemo_times
        elif name == "adaptive":
            from ..bird_policy import suppress, values

            profile = adaptive(ms)
            rule = profile["extension"]
            value, label = values(self.m, self.off, profile["rule"])
            signals = suppress(
                np.flatnonzero(value >= profile["rule"]["threshold"]), label, self.owners, self.off
            )
            if self.split == "test":
                assert self.original[ms] == signals
            waits = 8.0 if common or self.split == "dev" else self.waits
        else:
            raise ValueError(name)
        report = self.playback(signals, ms, rule, waits, details=True, check=True)
        if self.split == "test" and not common:
            key = str(ms)
            prev = (
                self.published["endings"]["nemo"]["fixed"][key]
                if name == "nemotron"
                else self.published["profiles"][f"delay{ms}_f20"]["adaptive"][key]
            )
            for a, b in (
                ("full", "full"),
                ("accepted", "accepted"),
                ("open", "playOpen"),
                ("pastMS", "playBeyondMS"),
            ):
                assert report["stats"][a] == prev[b], (a, report["stats"][a], prev[b])
        return report
