"""Score the exploratory 100 ms offset pairs without any further model selection."""

import copy
from pathlib import Path

import numpy as np

from ..recovery.budget import archived
from ..recovery.evaluate import differences, intervals
from ..recovery.grading import Corpus, adaptive
from .artifacts import LOCK, locked
from .bird_offsets import PHASES, alarms
from .bird_offsets import scores as bird_scores
from .bird_serial import SERIAL, checked, input_id
from .evaluate import GRIDS, RESULT, artifact, collect
from .offsets import subset
from .paths import OUT, digest, publish, read, write
from .policy import predict
from .robustness import EXTRA, TIERS
from .score import Playback, scenario
from .shifted import REPORT, scores, summarize, translate

PAIRS = OUT / "bird-pairs.json"


def old(base, phase, data):
    d = copy.copy(base)
    d.m = data
    d.hop = 80
    events, _, _ = alarms(data, d.off, d.lens)
    if phase:
        d = translate(d, phase)
    return {
        grid: Playback.playback(
            d,
            events,
            100,
            adaptive(100)["extension"],
            base.waits,
            details=True,
            check=grid == 20,
            grid=grid,
        )
        for grid in GRIDS
    }


def reference(base):
    r = old(base, 0, base.m)
    assert base.original[100] == {x["clip"]: x["signals"] for x in r[20]["clips"]}
    doc = read(RESULT)
    for grid in GRIDS:
        primary = doc["results"][str(grid)]["100"]["prior"]
        assert subset(r[grid]["stats"]) == subset(primary["stats"])
        other = read(artifact(grid, 100, "fast-primary"))
        pair = differences(r[grid], other)
        for key in ("ordinary", "confusable", "unmatched", "addedPass", "lostPass"):
            assert (
                pair[key]
                == doc["results"][str(grid)]["100"]["fast-primary"]["versus"]["prior"][key]
            )
    return r


def new(phase, settings, wait):
    if phase == 0:
        return {g: {t: read(artifact(g, 100, "fast-" + t)) for t in TIERS} for g in GRIDS}
    raw = scores(phase)
    d = translate(Playback("test", raw, 20), phase)
    out = {g: {} for g in GRIDS}
    for t in TIERS:
        cfg = settings[t]
        events = predict(d, cfg)
        for g in GRIDS:
            out[g][t] = collect(d, events, cfg, wait, g)
    return out


def pass_matrix(records):
    assert len(records) == 4
    keys = [(r["clip"], r["index"], r["word"]) for r in records[0]["words"]]
    assert len(keys) == len(set(keys))
    out = []
    for phase, q in zip(PHASES, records, strict=True):
        assert [(r["clip"], r["index"], r["word"]) for r in q["words"]] == keys
        assert all(
            b["a"] == a["a"] + phase and b["p"] == a["p"] + phase and b["b"] == a["b"] + phase
            for a, b in zip(records[0]["words"], q["words"], strict=True)
        )
        out.append([w["accepted"] for w in q["words"]])
    return np.array(out, dtype=bool)


def stable(a, b):
    assert a.shape == b.shape and a.shape[0] == 4
    x, y = a.all(0), b.all(0)
    return {
        "both": int((x & y).sum()),
        "added": int((~x & y).sum()),
        "lost": int((x & ~y).sum()),
        "neverToAlways": int((~a.any(0) & y).sum()),
        "alwaysToNever": int((x & ~b.any(0)).sum()),
    }


def affected(d, records, kind):
    groups = []
    for rec in records:
        groups.append({q["clip"] for q in rec["clips"] if d.rows[q["clip"]]["kind"] == kind})
    return {"any": len(set.union(*groups)), "all": len(set.intersection(*groups))}


def summarize_pair(d, baseline, variant, ci):
    results = []
    for a, b in zip(baseline, variant, strict=True):
        diff = differences(a, b)
        out = {
            k: diff[k]
            for k in (
                "netPass",
                "addedPass",
                "lostPass",
                "ordinary",
                "confusable",
                "unmatched",
                "within",
            )
        }
        out["withinThree"] = out["within"] and diff["unmatched"] <= 0
        if ci:
            out["intervals"] = intervals(d, a, b, "speaker")
        results.append(out)
    return {
        "change": results,
        "stable": stable(pass_matrix(baseline), pass_matrix(variant)),
        "within": sum(v["within"] for v in results),
        "withinThree": sum(v["withinThree"] for v in results),
    }


def collect_all():
    assert read(SERIAL)["source"] == input_id()
    config = {c["tier"]: c for c in locked()["settings"] if c["ms"] == 100 and c["hop"] == 20}
    assert set(config) == set(TIERS)
    d = Corpus("test")
    v = reference(d)
    wait = scenario(d.lens, archived(d) + 1.0)
    records = {g: {k: [] for k in ("adaptive", "batch", *TIERS)} for g in GRIDS}
    for phase in PHASES:
        main = v if phase == 0 else old(d, phase, checked(phase))
        batch = old(d, phase, bird_scores(phase))
        current = new(phase, config, wait)
        for g in GRIDS:
            row = records[g]
            row["adaptive"].append(main[g])
            row["batch"].append(batch[g])
            for tier in TIERS:
                row[tier].append(current[g][tier])
            print(
                phase,
                g,
                [
                    (x["stats"]["accepted"], x["stats"]["ordinary"], x["stats"]["confusable"])
                    for x in (batch[g], main[g], current[g]["primary"])
                ],
                flush=True,
            )
    return d, records


def main():
    d, records = collect_all()
    results = {}
    for g, group in records.items():
        data = results[g] = {}
        for k, series in group.items():
            x = summarize(series)
            if k == "primary":
                assert x == read(REPORT)["results"][str(g)]["100"]["fast"]
            if g == 10 and k in TIERS:
                assert x["alerts"] == read(EXTRA)["results"]["100"][k]["fast"]["alerts"]
            x["affected"] = {kind: affected(d, series, kind) for kind in ("ordinary", "confusable")}
            data[k] = x
        for tier in TIERS:
            data[tier]["versus"] = summarize_pair(
                d, group["adaptive"], group[tier], tier == "primary"
            )
        data["primary"]["versusBatch"] = summarize_pair(d, group["batch"], group["primary"], False)
    write(
        PAIRS,
        {
            "code": digest(Path(__file__)),
            "phases": list(PHASES),
            "results": results,
            "lock": digest(LOCK),
            "serial": digest(SERIAL),
            "rapid": digest(REPORT),
            "budgets": digest(EXTRA),
        },
    )
    publish(bird_scored=1)


if __name__ == "__main__":
    main()
