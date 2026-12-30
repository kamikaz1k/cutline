"""Diagnostic only. Sample an already frozen detector on four 80 ms decision schedules.

The acoustic histories, 20 ms smoothing, scores and thresholds stay fixed. This isolates
opportunity to fire and extend. It does not simulate rerunning a shifted speech encoder.
"""

import numpy as np

from ..nemotune.policy import values
from ..recovery.budget import archived
from ..recovery.grading import Corpus
from .artifacts import LOCK, available, locked
from .evaluate import GRIDS, RESULT, artifact
from .paths import BUDGETS, OUT, digest, read, write
from .policy import fire
from .predict import predictions
from .score import Playback, scenario

FIELDS = ("accepted", "full", "open", "ordinary", "confusable", "unmatched", "matched", "pastMS")


def subset(s):
    return {k: s[k] for k in FIELDS}


def on_grid(d, cfg, wait, grid, signals, activity, p):
    # Hide all off-grid evidence from the editor. FIFO completion and therefore
    # the earliest reachable mute boundary are non-decreasing within each clip.
    h = np.full_like(activity, -np.inf)
    h[p::4] = activity[p::4]
    dense = d.m
    d.m = np.broadcast_to(h[:, None, :], dense.shape)
    try:
        r = d.playback(signals, cfg["ms"], cfg["extension"], wait, details=True, grid=grid)
    finally:
        d.m = dense
    return r


def distribution(records, words):
    x = np.asarray([[r["accepted"] for r in rec["words"]] for rec in records], dtype=int)
    z = np.asarray([r["accepted"] for r in words], dtype=int)
    assert x.shape == (4, len(z))
    k = x.sum(axis=0)
    bins = np.bincount(k, minlength=5).tolist()
    wins = np.bincount(k[z > 0], minlength=5).tolist()
    return {
        "phaseCounts": bins,
        "fastPasses": wins,
        "any": int((k > 0).sum()),
        "all": int((k == 4).sum()),
        "phaseSensitive": int(((k > 0) & (k < 4)).sum()),
        "denseOnly": int(((k == 0) & (z == 1)).sum()),
        "lostFromEvery": int(((k == 4) & (z == 0)).sum()),
        "lostFromAny": int(((k > 0) & (z == 0)).sum()),
    }


def main():
    doc = read(RESULT)
    assert doc["lock"] == digest(LOCK)
    settings = [c for c in locked()["settings"] if c["hop"] == 20 and c["tier"] == "primary"]
    base = Corpus("test")
    wait = scenario(base.lens, archived(base) + 1.0)
    rows = {g: {} for g in GRIDS}
    for name in available("test"):
        group = [c for c in settings if c["name"] == name]
        if not group:
            continue
        d = Playback("test", predictions("test", name), 20)
        assert np.all(d.off % 4 == 0)
        activity = d.m[:, 5].copy()
        for cfg in group:
            ms = cfg["ms"]
            v, labels = values(d.m, d.off, cfg)
            full = fire(v, labels, d, cfg["threshold"])
            results = {grid: [] for grid in GRIDS}
            for p in range(4):
                mask = np.full_like(v, -np.inf)
                mask[p::4] = v[p::4]
                events = fire(mask, labels, d, cfg["threshold"])
                for grid in GRIDS:
                    q = on_grid(d, cfg, wait, grid, events, activity, p)
                    if p == 0:
                        assert q == read(artifact(grid, ms, "thin-primary"))
                    results[grid].append(q)
            for grid, records in results.items():
                a = read(artifact(grid, ms, "fast-primary"))
                assert full == {x["clip"]: x["signals"] for x in a["clips"]}
                rows[grid][ms] = {
                    "fast": subset(a["stats"]),
                    "slow": [subset(x["stats"]) for x in records],
                    **distribution(records, a["words"]),
                }
        del d
    for g in GRIDS:
        assert sorted(rows[g]) == list(BUDGETS)
    write(
        OUT / "offsets.json", {"source": digest(RESULT), "ticks": [20, 40, 60, 80], "results": rows}
    )


if __name__ == "__main__":
    main()
