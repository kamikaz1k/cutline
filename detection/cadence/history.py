"""Restore the paired historical continuous scores for the same PCM and grids."""

import numpy as np

from ..recovery.continuous import DEST as PRIOR
from ..recovery.continuous import audio
from .paths import BUDGETS, PREV, digest, read


def previous_audio(source):
    ref, pcm = audio(source)
    original = read(PRIOR / f"{source}-scores.json")
    secondary = read(PRIOR / f"{source}-alternatives.json")
    path = PREV / f"continuous/{source}-scores.json"
    tuned = read(path)
    fine = read(PREV / f"continuous/{source}-grid.json")
    assert fine["source"] == digest(path)
    for data in (original, secondary, tuned):
        assert data["source"] == ref["pcmSha256"]
    old = original["results"]
    main = {
        100: old["100"]["adaptive"],
        250: secondary["results"]["250"]["direct"],
        500: old["500"]["nemotron"],
    }
    grids = {20: {}, 10: {}}
    for ms in BUDGETS:
        g = fine["results"][str(ms)]
        # Using a finer mute start never changes the event from which the alert arose.
        # Prior Direct's recorded alerts here were independently reconstructed when
        # computing bounds. Its original 20 ms audio edits are available verbatim.
        restored = g["upper" if ms == 250 else "baseline"]
        item = main[ms]
        if ms == 250:
            assert item == g["lower"]
        for k in ("alerts", "matched", "words"):
            if k in item:
                assert item[k] == restored[k]
        grids[20][ms] = {**item, "unmatchedByTick": restored["unmatchedByTick"]}
        grids[10][ms] = g["matched"] if ms == 250 else g["baseline"]
    for g, group in grids.items():
        for ms, item in group.items():
            assert item["words"] == sum(len(x["events"]) for x in ref["clips"])
            assert all(
                0 <= a < b <= int(np.ceil(len(pcm) / 16)) and a % g == 0 for a, b in item["cuts"]
            )
    return grids


if __name__ == "__main__":
    for source in ("mix", "test"):
        for grid, group in previous_audio(source).items():
            for ms, item in group.items():
                print(source, grid, ms, item["accepted"], item["unmatchedByTick"])
