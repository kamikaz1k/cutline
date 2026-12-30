"""Paired, post-selection diagnostics. No thresholds, parameters or labels are changed."""

from collections import Counter
from itertools import combinations

from ..bird_data import manifest
from ..bird_end import reach
from ..recovery.continuous import audio
from ..recovery.evaluate import SUMMARY, details
from ..recovery.grading import Corpus
from ..recovery.stream_audit import corresponding, summarize
from .artifacts import LOCK, locked, work
from .evaluate import REPORT, SUMMARY_FILE
from .policy import REFERENCES, predict
from .predict import predictions
from .shared import BASE, BUDGETS, digest, read, write

AUDIT = REPORT / "audit.json"
NEGATIVES = ("ordinary", "confusable")


def check_partitions():
    splits = {s: manifest(s) for s in ("train", "dev", "test")}
    counts = {}
    for key in ("sha256", "id", "recording", "speaker"):
        groups = {
            s: {r[key] for r in rows if key != "speaker" or r["group_known"]}
            for s, rows in splits.items()
        }
        if any(a & b for a, b in combinations(groups.values(), 2)):
            raise ValueError(f"Overlap in {key} between partitions")
        counts[key] = {s: len(v) for s, v in groups.items()}
    for s, rows in splits.items():
        counts[s] = {
            "clips": len(rows),
            "unknown": sum(not r["group_known"] for r in rows),
            "timed": sum(len(r["times"]) for r in rows),
            "untimed": sum(r["kind"] == "target" and not r["times"] for r in rows),
            "words": dict(Counter(w for r in rows if r["times"] for w in r["words"])),
            "groups": len({r["speaker"] for r in rows if r["times"] and r["group_known"]}),
            "kinds": dict(Counter(r["kind"] for r in rows)),
        }
    return counts


def alerts(rows, before, after):
    """Count how many different clean clips acquired an alert, including offsetting losses."""
    differences = {}
    for group in NEGATIVES:
        a, b = [
            {x["clip"] for x in item["clips"] if rows[x["clip"]]["kind"] == group and x["alerts"]}
            for item in (before, after)
        ]
        differences[group] = {
            "before": len(a), "after": len(b), "new": len(b - a), "lost": len(a - b), "both": len(a & b)
        }
    return differences


def breakdown(words, ms):
    """Categorize each trial by its original matched alert. Arrival time cannot precede a closed tick."""
    counts = Counter()
    for w in words:
        if w["accepted"]:
            counts["pass"] += 1
        elif w["t"] is None:
            counts["unmatched"] += 1
        elif reach(w["t"], ms, 0.0) > w["p"]:
            counts["intrinsicLate"] += 1
        elif reach(w["t"], ms, w["latency"] + w["a"] - w["t"]) > w["p"]:
            counts["costLate"] += 1
        else:
            counts["short"] += 1
    return {k: counts[k] for k in ("pass", "unmatched", "intrinsicLate", "costLate", "short")}


def diagnostic(d, ms, cfg, previous, trial, comparison, selected):
    reported = trial["stats"]
    events = predict(d.m, d.off, d.owners, cfg)
    assert events == {r["clip"]: r["signals"] for r in trial["clips"]}
    checks = {}
    for cost in (0, 8, 10, 12, 20, 40):
        s = d.playback(events, ms, cfg["extension"], float(cost))["stats"]
        if cost == 8:
            assert s == comparison["common"]
        assert all(s[k] == reported[k] for k in (*NEGATIVES, "unmatched", "matched", "misses"))
        checks[cost] = {k: s[k] for k in ("accepted", "full", "open", "pastMS", "extraMS")}
    counts = breakdown(trial["words"], ms)
    assert counts["intrinsicLate"] + counts["costLate"] == reported["matchedLate"]
    assert counts["unmatched"] == reported["misses"] and counts["short"] == reported["matchedShort"]
    assert sum(counts.values()) == reported["n"] and counts["pass"] == reported["accepted"]
    assert checks[0]["accepted"] <= counts["pass"] + counts["costLate"] + counts["short"]
    deltas = Counter()
    for a, b in zip(previous["words"], trial["words"], strict=True):
        assert (a["clip"], a["index"]) == (b["clip"], b["index"])
        deltas[d.rows[a["clip"]]["speaker"]] += b["accepted"] - a["accepted"]
    gain = sum(deltas.values())
    assert gain == reported["accepted"] - previous["stats"]["accepted"]
    leave_one_out = [gain - s for s in deltas.values()]
    return {
        "timing": checks,
        "failure": counts,
        "cleanClips": alerts(d.rows, previous, trial),
        "subset": summarize(trial["words"], selected),
        "priorSubset": summarize(previous["words"], selected),
        "gainedGroups": sum(v > 0 for v in deltas.values()),
        "lostGroups": sum(v < 0 for v in deltas.values()),
        "leaveOutRange": [min(leave_one_out), max(leave_one_out)],
    }


def main():
    locked()
    folder, _ = work()
    worker = read(folder / "worker.json")
    for tag in ("tuned8", "tuned12"):
        assert len(worker["changes"][tag]) == 24 and min(worker["changes"][tag]) > 0
    data = read(SUMMARY_FILE)
    assert digest(LOCK) == data["lock"] and digest(SUMMARY) == data["prior"]
    history = read(SUMMARY)
    sample = check_partitions()
    d = Corpus("test")
    trial = read(REPORT / "tuned-primary-100.json")
    align = sum(w["p"] > w["a"] for w in trial["words"])
    assert sample["test"]["timed"] == 938 and align == 930
    ref, _ = audio("test")
    selected = corresponding(d.rows, ref)
    prior_audit = read(BASE / "continuous" / "test-audit.json")
    assert prior_audit["source"] == ref["pcmSha256"]
    out = {"source": digest(SUMMARY_FILE), "samples": sample, "first": align, "measurements": {}}
    last = None
    for ms in BUDGETS:
        k = str(ms)
        prior = REFERENCES[ms]
        before = data["baselines"][k][prior]
        entries = history["results"][k]
        control = entries["adaptive"]["stats"]
        assert before["accepted"] == max(
            v["stats"]["accepted"]
            for v in entries.values()
            if all(v["stats"][q] <= control[q] for q in NEGATIVES)
        )
        previous = details(prior, ms)
        assert previous["stats"] == before
        profile = data["results"][k]["tuned-primary"]
        cfg = profile["setting"]
        trial = read(REPORT / f"tuned-primary-{ms}.json")
        assert trial["stats"] == profile["stats"]
        if last != cfg["name"]:
            last = cfg["name"]
            d.m = predictions("test", last)
        record = diagnostic(d, ms, cfg, previous, trial, profile, selected)
        assert prior_audit["comparison"][k][prior]["isolated"] == record["priorSubset"]
        out["measurements"][k] = record
        print(ms, record["failure"], [s["accepted"] for s in record["timing"].values()], flush=True)
    write(AUDIT, out)


if __name__ == "__main__":
    main()
