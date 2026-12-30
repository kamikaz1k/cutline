"""Secondary checks on recorded uninterrupted scores. No threshold search or inference."""

import runpy
from types import SimpleNamespace

import numpy as np

from ..nemotune.grid_stream import stats as score80
from ..recovery.continuous import audio
from .artifacts import LOCK, locked
from .history import previous_audio
from .paths import BUDGETS, OUT, PREV, ROOT, digest, read, write
from .policy import predict
from .score import queued
from .stream import sources
from .stream import stats as score20

DEST = ROOT / "continuous"
REPORT = OUT / "continuity.json"


def stalls(cost, waits):
    assert len(cost) == len(waits)
    out = {}
    for ms in (20, 40, 80, 100, 230, 250, 480, 500):
        over = waits > ms
        changes = np.diff(np.r_[False, over, False].astype(int))
        spans = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
        assert sum(spans) == over.sum()
        out[ms] = {
            "wait": int(over.sum()),
            "compute": int((cost > ms).sum()),
            "runs": len(spans),
            "longest": int(spans.max(initial=0)),
        }
    return out


def checks():
    name = "step8"
    lock = locked()
    cfg = {(c["hop"], c["ms"]): c for c in lock["settings"] if c["tier"] == "primary"}
    assert len(cfg) == 6 and {c["name"] for c in cfg.values()} == {name}
    original = previous_audio("test")
    ref, pcm = audio("test")
    assert ref["samples"] == len(pcm) == 18516160
    source = DEST / "test-scores.json"
    score = read(source)
    path = DEST / f"test-{name}.npz"
    tape = read(path.with_suffix(".json"))
    assert tape["trace"] == digest(path) and tape["stamp"]["files"] == sources()
    assert (
        digest(LOCK) == score["lock"]
        and ref["pcmSha256"] == score["source"] == tape["stamp"]["pcm"]
    )
    prior = PREV / "continuous/test-grid.json"
    historic = read(prior)
    assert historic["source"] == digest(PREV / "continuous/test-scores.json")
    limits = historic["results"]["250"]
    direct = {
        "lower": limits["lower"]["accepted"],
        "upper": limits["upper"]["accepted"],
        "errors": limits["upper"]["unmatchedByTick"],
    }
    with np.load(path, allow_pickle=False) as f:
        cost = f["serviceNS"] / 1e6
        scores = f["scores"]
    assert scores.shape == (len(cost), 15, 5)
    waits = queued(cost, [len(cost)])
    # A second, scalar queue confirms the vector implementation and end conditions.
    serial = []
    last = 0.0
    for service in cost:
        last = max(0, last - 20) + service
        serial.append(last)
    np.testing.assert_allclose(waits, serial, rtol=0, atol=1e-5)
    met = score["processing"][name]
    assert met["behind"] == int((waits > 20).sum())
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    out = {10: {}, 20: {}}
    histories = {
        "recorded": waits,
        "mean_schedule": queued(
            np.tile(
                [float(read(OUT / "comparison.json")["full"]["mean"]), 8, 8, 8], len(cost) // 4
            ),
            [len(cost)],
        ),
        "common": np.full_like(waits, 8.0),
        "no_compute": np.zeros_like(waits),
    }
    for ms in BUDGETS:
        for group in out.values():
            group[ms] = {}
        for k, r, h in (("fast", 20, 20), ("thin", 20, 80), ("slow", 80, 80)):
            c = cfg[r, ms]
            z = scores[:: r // 20]
            data = SimpleNamespace(
                hop=r, m=z, off=np.zeros(1, np.int64), owners=np.zeros(len(z), np.int32)
            )
            events = predict(data, c, thin=k == "thin").get(0, [])
            if k == "fast":
                assert events == tape["events"][str(ms)]
            assert all((t - 20) % h == 0 for _, t in events)
            grade = score20 if h == 20 else score80
            for grid, group in out.items():
                row = group[ms][k] = {}
                for key, trace in histories.items():
                    q = grade(
                        ref, scorer, ms, c, events, scores[:: h // 20], trace[:: h // 20], grid
                    )
                    if key == "recorded":
                        if k == "fast":
                            assert all(
                                score["results"][str(grid)][str(ms)]["primary"][a] == v
                                for a, v in q.items()
                            )
                        row.update({a: v for a, v in q.items() if a != "cuts"})
                    assert (
                        q["unmatchedByTick"] == row["unmatchedByTick"]
                        and q["matched"] == row["matched"]
                    )
                    row[key] = q["accepted"]
                old = original[grid][ms]["unmatchedByTick"]
                row["within"] = all(
                    row["unmatchedByTick"][q] <= old[q] for q in ("ordinary", "confusable")
                )
        for grid, group in out.items():
            print(
                grid,
                ms,
                [
                    (k, rec["accepted"], rec["unmatchedByTick"], rec["within"])
                    for k, rec in group[ms].items()
                ],
            )
    write(
        REPORT,
        {
            "source": digest(source),
            "prior": digest(prior),
            "direct": direct,
            "stalls": stalls(cost, waits),
            "results": out,
        },
    )


if __name__ == "__main__":
    checks()
