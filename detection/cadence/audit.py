"""Secondary diagnostics. Use only preselected events and never change thresholds."""

from collections import Counter, defaultdict

import numpy as np

from ..nemotune.audit import check_partitions
from ..nemotune.precision import start_ms
from ..recovery.budget import archived
from ..recovery.continuous import audio
from ..recovery.evaluate import same_words
from ..recovery.grading import Corpus
from ..recovery.stream_audit import corresponding, summarize
from .artifacts import LOCK, available, locked
from .evaluate import GRIDS, RESULT, artifact, references
from .paths import BUDGETS, OUT, PREV, ROOT, digest, read, write
from .policy import CAPS, predict
from .predict import predictions
from .score import Playback, queued

AUDIT = OUT / "audit.json"


def failures(words, ms, grid):
    counts = Counter()
    for w in words:
        if w["accepted"]:
            counts["pass"] += 1
        elif w["t"] is None:
            counts["unmatched"] += 1
        elif start_ms(w["t"], 0, ms, grid) > w["p"]:
            counts["lateAtZero"] += 1
        elif start_ms(w["t"], w["latency"] + w["a"] - w["t"], ms, grid) > w["p"]:
            counts["serviceLate"] += 1
        else:
            counts["short"] += 1
    return {k: counts[k] for k in ("pass", "unmatched", "lateAtZero", "serviceLate", "short")}


def pairs(d, old, trial, selected, ms, grid):
    by_class = defaultdict(Counter)
    by_speaker = Counter()
    phases = Counter()
    counts = Counter()
    for a, b in same_words(old, trial):
        gain = b["accepted"] - a["accepted"]
        by_speaker[d.rows[b["clip"]]["speaker"]] += gain
        by_class[b["word"]].update(
            n=1,
            old=a["accepted"],
            new=b["accepted"],
            gain=int(gain > 0),
            lost=int(gain < 0),
            full=b["full"],
            open=b["open"],
            matched=b["matched"],
        )
        if b["accepted"]:
            phase = (b["t"] - 20) % 80
            assert phase in (0, 20, 40, 60)
            phases[phase] += 1
            # Even giving a free decision at the next conventional tick would be late.
            next_clock = b["t"] + (-phase) % 80
            if start_ms(next_clock, 0.0, ms, grid) > b["p"]:
                counts["timeCritical"] += 1
                counts["criticalNew"] += int(gain > 0)
        if a["accepted"] and b["accepted"]:
            counts["both"] += 1
        if gain > 0 and a["matched"]:
            counts["repaired"] += 1
        if gain > 0 and not a["matched"]:
            counts["newMatch"] += 1
    s = trial["stats"]
    f = failures(trial["words"], ms, grid)
    assert f["lateAtZero"] + f["serviceLate"] == s["matchedLate"]
    assert f["short"] == s["matchedShort"] and f["unmatched"] == s["misses"]
    assert sum(f.values()) == 938 and f["pass"] == sum(phases.values()) == s["accepted"]
    net = sum(by_speaker.values())
    assert net == s["accepted"] - old["stats"]["accepted"]
    leave = [net - x for x in by_speaker.values()]
    return {
        "counts": dict(counts),
        "byWord": dict(by_class),
        "failure": f,
        "phases": dict(phases),
        "gainedGroups": sum(v > 0 for v in by_speaker.values()),
        "lostGroups": sum(v < 0 for v in by_speaker.values()),
        "leaveOut": [min(leave), max(leave)],
        "subset": summarize(trial["words"], selected),
        "oldSubset": summarize(old["words"], selected),
    }


def measure():
    locked()
    doc = read(RESULT)
    sample = check_partitions()
    assert sample == read(PREV / "results/audit.json")["samples"]
    assert doc["lock"] == digest(LOCK)
    base = Corpus("test")
    full = archived(base) + 1.0
    past = references(base, full)
    align = sum(x is not None for values in base.marks.values() for x in values)
    assert align == 930
    ref, _ = audio("test")
    selected = corresponding(base.rows, ref)
    assert len(selected) == 236
    diagnostics = {}
    for grid in GRIDS:
        diagnostics[grid] = {}
        for ms in BUDGETS:
            group = {}
            for tier in CAPS[ms]:
                label = "fast-" + tier
                trial = read(artifact(grid, ms, label))
                row = doc["results"][str(grid)][str(ms)][label]
                assert trial["stats"] == row["stats"]
                p = pairs(base, past[grid, ms]["prior"], trial, selected, ms, grid)
                assert (
                    p["counts"].get("repaired", 0) + p["counts"].get("newMatch", 0)
                    == row["versus"]["prior"]["addedPass"]
                )
                group[tier] = p
            diagnostics[grid][ms] = group
    write(
        AUDIT,
        {"source": digest(RESULT), "samples": sample, "first": align, "diagnostics": diagnostics},
    )


def service():
    """Replay selected events against costs recorded during the uninterrupted run.

    The phases stay synchronized. Vary which part of the service trace overlaps any target.
    Preserve consecutive stalls, with the same clip resets as the original benchmark. These
    ranges reflect timing variation, not uncertainty about generalizing to other speakers.
    """
    locked()
    doc = read(RESULT)
    live = ROOT / "continuous/test-scores.json"
    record = read(live)
    assert record["lock"] == doc["lock"] == digest(LOCK)
    out = {}
    for name in available("test"):
        items = []
        for ms in BUDGETS:
            row = doc["results"]["20"][str(ms)]["fast-primary"]
            if row["setting"]["name"] == name:
                items.append((ms, row))
        if not items:
            continue
        path = ROOT / f"continuous/test-{name}.npz"
        assert record["processing"][name]["trace"] == digest(path.with_suffix(".json"))
        assert read(path.with_suffix(".json"))["trace"] == digest(path)
        with np.load(path, allow_pickle=False) as data:
            cost = data["serviceNS"] / 1e6
        assert len(cost) % 4 == 0
        d = Playback("test", predictions("test", name), 20)
        by_ms = {}
        for ms, row in items:
            cfg = row["setting"]
            alerts = predict(d, cfg)
            rec = read(artifact(20, ms, "fast-primary"))
            assert alerts == {v["clip"]: v["signals"] for v in rec["clips"]}
            assert d.playback(alerts, ms, cfg["extension"], 8.0)["stats"] == row["common"]
            by_ms[ms] = alerts
            out[ms] = {g: {"offsets": []} for g in GRIDS}
        n = len(d.m)
        for j in range(-1, 12):
            if j < 0:
                wait = 0.0
            else:
                shifted = np.roll(cost, 4 * (j * (len(cost) // 4) // 12))
                wait = queued(np.resize(shifted, n), d.lens)
            for ms, row in items:
                for grid in GRIDS:
                    s = d.playback(by_ms[ms], ms, row["setting"]["extension"], wait, grid=grid)[
                        "stats"
                    ]
                    assert all(
                        s[k] == row["stats"][k]
                        for k in ["ordinary", "confusable", "unmatched", "matched"]
                    )
                    bucket = out[ms][grid]
                    if j < 0:
                        bucket["zero"] = s["accepted"]
                    else:
                        bucket["offsets"].append(s["accepted"])
        for ms, row in items:
            for grid in GRIDS:
                offsets = out[ms][grid]["offsets"]
                assert len(offsets) == 12
                out[ms][grid].update(
                    min=min(offsets), max=max(offsets), median=float(np.median(offsets))
                )
        del d
    assert sorted(out) == list(BUDGETS)
    write(OUT / "service.json", {"source": digest(RESULT), "costs": digest(live), "replay": out})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", action="store_true")
    a = parser.parse_args()
    if a.service:
        service()
    else:
        measure()
