"""Use the existing one-alert accounting with explicit decision and editing clocks."""

from collections import Counter

import numpy as np

from ..bird_data import phones
from ..bird_end import active_trace, endpoint, exposure, grade, merged
from ..nemotune.precision import start_ms
from ..recovery.observations import clocks, inputs
from ..score import pair


def queued(costs, lengths):
    """Per-tick elapsed time, including earlier work. Never borrow time across recordings."""
    costs = np.asarray(costs, dtype=np.float64)
    sizes = np.asarray(lengths, dtype=np.int64)
    assert sizes.sum() == len(costs) and (sizes > 0).all() and (costs >= 0).all()
    waits = np.empty_like(costs)
    j = 0
    times = 20 * np.arange(1, int(sizes.max()) + 1, dtype=np.float64)
    for n in sizes:
        sl = slice(j, j + n)
        work = np.cumsum(costs[sl])
        release = times[:n]
        waits[sl] = work + np.maximum.accumulate(release - work + costs[sl]) - release
        j += n
    assert np.all(waits + 1e-6 >= costs)
    return waits


def scenario(lengths, full=16.0, light=8.0):
    """Input lengths are in original 80 ms ticks. All four phases run for both controls."""
    costs = np.full(int(lengths.sum()) * 4, light, dtype=np.float64)
    costs[::4] = full
    return queued(costs, 4 * lengths)


class Playback:
    def __init__(self, split, z, hop):
        assert hop in (20, 80) and z.shape[1:] == (15, 5)
        self.split = split
        self.hop = hop
        self.rows = inputs(split)
        self.marks = phones(split, self.rows)
        lens, off = clocks(self.rows)
        assert len(z) == 4 * lens.sum()
        self.lens = lens * (80 // hop)
        self.off = off * (80 // hop)
        self.m = z[:: hop // 20]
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

    def playback(self, events, ms, extension, waits=8.0, details=False, check=False, grid=20):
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
                observed = {t: float(later[(t - 20) // self.hop]) for _, t in signals}
            if isinstance(extension, int):
                trace = {}
            else:
                trace = active_trace(signals, self.m[block], hop=self.hop, waits=later)
            if check:
                times[i] = observed
                traces[i] = trace
            spans = {
                t: (
                    start_ms(t, observed[t], ms, grid),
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
            assert grid == 20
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
