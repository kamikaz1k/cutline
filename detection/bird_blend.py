"""Development-only check for complementary coverage from heads on the same encoder."""

import itertools
import sys

import numpy as np

from .bird_choose import experiment
from .bird_data import PILOT
from .bird_features import Features
from .bird_policy import Development
from .earlybird_corpus import write


def blend(scores, runs):
    """Average evidence only from windows each model was trained to predict."""
    joint = [i for i in runs if i != 2]
    if not joint:
        raise ValueError("At least one jointly trained head is required")
    total = scores[joint[0]].copy()
    for i in joint[1:]:
        total += scores[i]
    if 2 in runs:
        total[:, 2:5] += scores[2][:, 2:5]
    total[:, :2] /= len(joint)
    total[:, 2:5] /= len(runs)
    total[:, 5:] /= len(joint)
    return total


def screen(runs):
    assert set(runs).issubset({1, 2, 3, 4})
    data = Features("dev", verify=False)
    dev = Development(data)
    out = {}
    saved = {}
    for run in runs:
        folder, meta = experiment(run)
        assert "encoder" not in meta
        saved[run] = np.load(folder / "dev.npy", allow_pickle=False, mmap_mode="r")
    for n in range(1, min(3, len(runs)) + 1):
        for ids in itertools.combinations(runs, n):
            if ids == (2,):
                continue
            signals = blend(saved, ids)
            results = dev.select(signals)
            best = max(results, key=lambda r: r["score"])
            key = "-".join(str(i) for i in ids)
            out[key] = best
            print(
                key,
                round(best["score"], 1),
                *[best["metrics"][k] for k in ["100", "250", "500", "confusable"]],
                flush=True,
            )
            del signals
    write(PILOT / ("screen-" + "-".join(str(i) for i in runs) + ".json"), out)


if __name__ == "__main__":
    screen([int(r) for r in sys.argv[1:]])
