"""Secondary analysis of 10 ms mute starts. Freeze alerts, service, hold and safety."""

import math
from collections import Counter

from ..bird_end import active_trace, endpoint, exposure, merged
from ..recovery.budget import archived
from ..recovery.calibrate import locked as prior_lock
from ..recovery.evaluate import details, differences, intervals
from ..recovery.grading import Corpus, adaptive, pending
from ..recovery.live import charge
from .artifacts import LOCK, locked
from .audit import alerts
from .evaluate import REPORT, SUMMARY_FILE
from .policy import REFERENCES
from .predict import predictions
from .shared import BUDGETS, digest, read, write

PRECISION = REPORT / "edit-precision.json"


def start_ms(t, wait, delay, grid):
    """Round strictly toward not-yet-released audio, retaining the full 20 ms safety."""
    if grid not in (10, 20):
        raise ValueError("Expected a 10 or 20 ms grid")
    return max(0, math.ceil((t + wait + 20 - delay) / grid) * grid)


def refine(d, old, ms, ext, waits, grid):
    stats = Counter()
    by_clip, by_word = [], []
    cuts = {}
    lookup = {}
    for item in old["clips"]:
        i = item["clip"]
        row = d.rows[i]
        kind = row["kind"]
        off = d.off[i]
        block = slice(off, off + d.lens[i])
        observed = None if isinstance(waits, dict) else waits[block]
        events = item["signals"]
        trace = {} if isinstance(ext, int) else active_trace(events, d.m[block], waits=observed)
        spans = {}
        for _, t in events:
            service = waits[i][t] if observed is None else float(observed[(t - 20) // 80])
            start = start_ms(t, service, ms, grid)
            # All possible ends are multiples of 20. Testing whether a later
            # update can still join them is identical on these two grids.
            end = endpoint(t, ms, service, trace.get(t, []), ext)
            assert end % 20 == 0
            stop = min(row["samples"] / 16, end)
            spans[t] = (start, stop)
        lookup[i] = spans
        edits = cuts[i] = merged(spans.values())
        removed = sum(b - a for a, b in edits)
        extra = 0
        if kind in ("ordinary", "confusable"):
            stats[kind] += len(events)
            stats[kind + "MS"] += removed
            stats[kind + "Cuts"] += len(edits)
        elif i in d.words:
            overlap = sum(
                max(0, min(b, v) - max(a, u)) for a, b in edits for u, v in merged(row["times"])
            )
            extra = removed - overlap
            stats["extraMS"] += extra
        if grid == 20:
            assert edits == item["edits"] and removed == item["removed"] and extra == item["extra"]
        by_clip.append(dict(item, edits=edits, removed=removed, extra=extra))
    for word in old["words"]:
        i = word["clip"]
        a, b, p = word["a"], word["b"], word["p"]
        left, right = lookup.get(i, {}).get(word["t"], (0, 0))
        heard = exposure(a, b, p, cuts.get(i, []))
        w = dict(
            word,
            accepted=int(left <= p and right >= b),
            full=int(left <= a and right >= b),
            matchedOverlap=int(left < b and right > a),
            open=heard["playOpen"],
            pastMS=heard["playBeyondMS"],
            audibleMS=heard["playAudibleMS"],
            usable=heard["playAllowed"],
            playedFull=heard["playFull"],
        )
        if grid == 20:
            assert word == w
        assert w["accepted"] >= word["accepted"] and w["pastMS"] <= word["pastMS"]
        by_word.append(w)
        for key in (
            "accepted",
            "full",
            "matched",
            "open",
            "pastMS",
            "audibleMS",
            "usable",
            "playedFull",
        ):
            stats[key] += w[key]
    stats["unmatched"] = old["stats"]["unmatched"]
    stats["n"] = len(by_word)
    if grid == 20:
        assert all(old["stats"][k] == v for k, v in stats.items())
    assert all(
        old["stats"][k] == stats[k] for k in ("ordinary", "confusable", "unmatched", "matched", "n")
    )
    return {"stats": dict(stats), "clips": by_clip, "words": by_word}


def check_grids(d, old, ms, ext, waits):
    refine(d, old, ms, ext, waits, 20)
    return refine(d, old, ms, ext, waits, 10)


def main():
    locked()
    summary = read(SUMMARY_FILE)
    assert summary["lock"] == digest(LOCK)
    out = {"source": digest(SUMMARY_FILE), "grid": 10, "safety": 20, "results": {}}
    d = Corpus("test")
    fp_wait = pending(archived(d) + 1.0, d.lens)
    (direct,) = (
        s
        for s in prior_lock()["settings"]
        if s["ms"] == 250 and s["kind"] == "direct" and s["tier"] == "adaptive_limit"
    )
    old_waits = {100: d.waits, 250: charge(d, direct["net"]), 500: d.nemo_times}
    for ms in BUDGETS:
        k = str(ms)
        d.m = d.data["m"]
        prev = REFERENCES[ms]
        before = details(prev, ms)
        assert before["stats"] == summary["baselines"][k][prev]
        baseline = check_grids(
            d, before, ms, 240 if ms == 500 else adaptive(ms)["extension"], old_waits[ms]
        )
        group = out["results"][ms] = {"prior": baseline["stats"]}
        for tier in ("primary", "matched"):
            tag = "tuned-" + tier
            original = read(REPORT / f"{tag}-{ms}.json")
            rec = summary["results"][k][tag]
            assert rec["stats"] == original["stats"]
            cfg = rec["setting"]
            if tier == "primary":
                name = cfg["name"]
                d.m = predictions("test", name)
            assert cfg["name"] == name
            after = check_grids(d, original, ms, cfg["extension"], fp_wait)
            changes = differences(baseline, after)
            group[tier] = {
                "stats": after["stats"],
                "versus": changes,
                "intervals": intervals(d, baseline, after, "speaker"),
                "churn": alerts(d.rows, baseline, after),
            }
            if tier == "matched":
                group["matched20CI"] = intervals(d, before, original, "speaker")
                frozen = summary["results"][k]["frozen-matched"]
                control = read(REPORT / f"frozen-matched-{ms}.json")
                assert control["stats"] == frozen["stats"]
                d.m = predictions("test", frozen["setting"]["name"])
                fixed = check_grids(d, control, ms, frozen["setting"]["extension"], fp_wait)
                group["frozenMatched"] = {
                    "stats": fixed["stats"],
                    "versus": differences(fixed, after),
                    "intervals": intervals(d, fixed, after, "speaker"),
                    "originalCI": intervals(d, control, original, "speaker"),
                }
            print(
                ms,
                tier,
                baseline["stats"]["accepted"],
                after["stats"]["accepted"],
                changes["netPass"],
                changes["within"],
                flush=True,
            )
    write(PRECISION, out)


if __name__ == "__main__":
    main()
