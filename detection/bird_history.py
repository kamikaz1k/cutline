"""Development ablation. Require consistent onset age across up to three previous decisions."""

import sys

import numpy as np

from .bird_data import PILOT
from .bird_features import Features
from .bird_policy import Development, cutoff, rank, suppress
from .earlybird_corpus import write


def tracks(raw, offsets):
    """Each row is evidence for 100/180/260/340–420/500–580 ms at this instant."""
    s = raw
    first = 0.68 * s[:, 0] + 0.32 * s[:, 6]
    second = 0.50 * s[:, 1] + 0.30 * s[:, 7] + 0.20 * s[:, 0]
    third = 0.46 * s[:, 1] + 0.30 * s[:, 7] + 0.24 * s[:, 2]
    fourth = s[:, 2]
    fifth = s[:, 3]

    def past(x, k):
        v = np.roll(x, k, axis=0)
        for j in range(k):
            ix = offsets + j
            v[ix[ix < len(x)]] = -25
        return v

    return [
        first,
        0.75 * second + 0.25 * past(first, 1),
        0.72 * third + 0.28 * past(second, 1),
        np.maximum(
            0.56 * fourth + 0.34 * past(third, 1) + 0.10 * past(second, 2),
            0.46 * fourth + 0.31 * past(fourth, 1) + 0.23 * past(third, 2),
        ),
        np.maximum(
            0.36 * fifth + 0.31 * past(fourth, 1) + 0.21 * past(fourth, 2) + 0.12 * past(third, 3),
            0.34 * fifth + 0.25 * past(fifth, 1) + 0.24 * past(fourth, 2) + 0.17 * past(fourth, 3),
        ),
    ]


def evidence(inputs, early, middle, recovery):
    a, b, c, d, e = inputs
    return np.maximum(
        np.maximum(a + early, b + middle), np.maximum(c + middle, np.maximum(d, e + recovery))
    )


def study(dev, inputs):
    results = []
    for early in (-5, 0, 2):
        for middle in (-3, -1, 0, 1.5):
            for late in (-4, 0, 1.5):
                y = evidence(inputs, early, middle, late)
                labels = np.argmax(y, axis=1) + 1
                v = y[np.arange(len(y)), labels - 1]
                threshold = cutoff(v, labels, dev.clean, dev.owners, dev.offsets, 20)
                events = suppress(np.flatnonzero(v >= threshold), labels, dev.owners, dev.offsets)
                m = dev.grade(events)
                results.append(
                    {
                        "rule": {
                            "early": early,
                            "middle": middle,
                            "recovery": late,
                            "threshold": threshold,
                        },
                        "metrics": m,
                        "score": rank(m),
                    }
                )
    return results


if __name__ == "__main__":
    from .bird_end import dev_study

    data = Features("dev", verify=False)
    dev = Development(data)
    for arg in sys.argv[1:]:
        folder = PILOT / f"run-{int(arg):02d}"
        dest = folder / "history-check"
        dest.mkdir(exist_ok=True)
        raw = np.load(folder / "dev.npy", mmap_mode="r", allow_pickle=False)
        inputs = tracks(raw, dev.offsets)
        results = study(dev, inputs)
        write(dest / "grid.json", results)
        for key in ("100", "250", "500"):
            winner = max(results, key=lambda r, key=key: (r["metrics"][key], r["score"]))
            print("Max", key, winner["metrics"][key], winner["metrics"]["confusable"], flush=True)
        best = max(results, key=lambda r: r["score"])
        print("Common", best, flush=True)
        q = best["rule"]
        y = evidence(inputs, q["early"], q["middle"], q["recovery"])
        cls = np.argmax(y, axis=1) + 1
        events = suppress(
            np.flatnonzero(np.max(y, axis=1) >= q["threshold"]), cls, dev.owners, dev.offsets
        )
        assert dev.grade(events) == best["metrics"]
        dev_study(dev, data, events, raw, best["metrics"], dest)
