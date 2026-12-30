"""Replay historical incumbents without using any student predictions or decisions."""

from pathlib import Path

import numpy as np

from ..cadence.policy import predict
from ..cadence.predict import predictions
from ..cadence.score import Playback, scenario
from ..recovery.budget import archived
from ..recovery.grading import Corpus
from ..student.evaluate import incumbent
from ..student.shared import BUDGETS, LIMITS
from .common import CAD, PREV, ROOT, read, sha, write

COMMON = {100: 161, 250: 607, 500: 743}
TARGETS = {100: 149, 250: 572, 500: 704}
CONTROL = ROOT / "controls.json"
COSTS = ROOT / "historical-ms.npy"


def preflight():
    d = Corpus("test")
    service = archived(d) + 1.0
    waits = scenario(d.lens, service, 8.0)
    nominal = scenario(d.lens)
    assert len(waits) == 2843872 and len(d.rows) == 10610
    assert active_counts(d) == (938, 8)
    print("Median full step", float(np.median(service)), "ms", flush=True)
    refs = {ms: incumbent(ms) for ms in BUDGETS}
    archive = read(CAD / "selection.json")
    z = predictions("test", "step8")
    player = Playback("test", z, 20)
    assert d.words == player.words and player.rows == d.rows
    summary = {}
    for ms in BUDGETS:
        engine = "rapid" if ms != 500 else "staged"
        old = refs[ms]
        assert old["stats"]["n"] == 938
        limit = LIMITS[ms]
        assert (
            tuple(old["stats"][k] for k in ("accepted", "ordinary", "confusable"))
            == limit
        )
        assert (limit[0] * 95 + 99) // 100 == TARGETS[ms]
        source = PREV / "fresh/grades"
        ref = read(source / f"{engine}-old.json")[str(ms)]
        for mode in ("common", "app"):
            assert sha(source / ref[mode]["file"]) == ref[mode]["sha"]
        equal = ref["common"]["stats"]
        assert equal["accepted"] == COMMON[ms]
        fixed = None
        if ms != 500:
            (cfg,) = [
                c
                for c in archive["settings"]
                if c["hop"] == 20 and c["tier"] == "primary" and c["ms"] == ms
            ]
            assert cfg["name"] == "step8"
            events = predict(player, cfg)
            assert events == {r["clip"]: r["signals"] for r in old["clips"]}

            def replay(w, events=events, ms=ms, cfg=cfg):
                return player.playback(
                    events, ms, cfg["extension"], w, grid=10, details=True
                )

            actual = replay(waits)
            assert actual["stats"] == old["stats"] and actual["words"] == old["words"]
            fixed = replay(nominal)["stats"]
            assert replay(8.0)["stats"]["accepted"] == COMMON[ms]
        summary[str(ms)] = {
            "historical": old["stats"],
            "fixed": fixed,
            "common": equal,
            "app": ref["app"]["stats"],
            "target": TARGETS[ms],
            "engine": engine,
        }
        print(
            ms,
            "baseline",
            limit,
            "uniform",
            equal["accepted"],
            "fixed",
            fixed and fixed["accepted"],
            flush=True,
        )
    if COSTS.exists():
        np.testing.assert_array_equal(np.load(COSTS, allow_pickle=False), waits)
    else:
        np.save(COSTS, waits, allow_pickle=False)
    rec = {
        "waits": sha(COSTS),
        "results": summary,
        "hours": player.hours,
        "rows": len(d.rows),
        "population": sha(Path("artifacts/detection/test.jsonl")),
        "steps": len(waits),
        "median": float(np.median(service)),
    }
    if CONTROL.exists():
        assert rec == read(CONTROL)
    else:
        write(CONTROL, rec)


def active_counts(d):
    n = sum(len(v) for v in d.words.values())
    missing = sum(
        p is None for row in d.rows if row["times"] for p in d.marks[row["id"]]
    )
    return n, missing


if __name__ == "__main__":
    preflight()
