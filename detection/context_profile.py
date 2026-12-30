"""Measure available prior audio and timing sensitivity without changing any detector."""

from collections import Counter

import numpy as np

from .corpus import dataset, ROOT, write
from .score import pair, predictions, output_path


def summary(rows):
    onsets = np.asarray([on for row in rows for on, _ in row["times"]])
    durations = np.asarray([off - on for row in rows for on, off in row["times"]])
    edges = [0, 500, 2000, 4480, 10000, 30000, np.inf]
    return dict(
        timed=len(onsets),
        median_onset_ms=float(np.median(onsets)),
        available_history_ms={
            str(left): int(((onsets >= left) & (onsets < right)).sum())
            for left, right in zip(edges[:-1], edges[1:], strict=True)
        },
        median_duration_ms=float(np.median(durations)),
        ending_within={str(t): int((durations <= t).sum()) for t in (100, 250, 350, 500)},
        early_80ms_aligned=int((onsets % 80 == 0).sum()),
        repeated_in_clip=sum(max(len(r["times"]) - 1, 0) for r in rows),
    )


def sensitivity(rows, events, extra=40):
    # Use fixed decisions and their original one-to-one assignments. Count how
    # many still fall in a 500 ms window if its assumed origin moves one tick.
    relative = []
    at_boundary = Counter()
    for r in rows:
        if not r["times"]:
            continue
        found = pair(r, events[r["id"]])
        for i, (start, end) in enumerate(r["times"]):
            if i in found:
                dt = found[i] - start
                relative.append(dt)
                at_boundary[dt] += 1
    x = np.asarray(relative)
    return dict(
        extra_ms=extra,
        within500={
            str(shift): int(((x >= shift) & (x + extra <= 500 + shift)).sum())
            for shift in (-80, -40, 0, 40, 80)
        },
        onset_histogram=dict(sorted(at_boundary.items())),
    )


def main():
    profile = {key: summary(dataset(key)) for key in ("train", "dev", "test")}
    rows = dataset("test")
    profile["timing"] = {
        k: sensitivity(rows, predictions(output_path("test", k), "early"))
        for k in ("matchbox", "head", "balanced", "blend", "staged", "stagedtext")
    }
    print(profile["test"], profile["timing"]["stagedtext"])
    write(ROOT / "context-profile.json", profile)


if __name__ == "__main__":
    main()
