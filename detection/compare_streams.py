"""Compare the two 80 ms encoder implementations on an uninterrupted development stream."""

from collections import Counter
import itertools

import numpy as np
from .bench import sample, time_stream
from .corpus import ROOT, write
from .direct import load_head
from .fast import CachedEncoder
from . import nemotron as engine
from .signal import Detector


def changes(first, second):
    """Associate the nearest same-class event within a single update for this QA trace."""
    left = Counter((c, t) for c, t in first)
    right = Counter((c, t) for c, t in second)
    exact = sum((left & right).values())
    earlier = sorted((left - right).elements(), key=lambda p: p[1])
    later = list((right - left).elements())
    moved = Counter()
    missed = []
    for c, t in earlier:
        for dt in (-80, 80):
            if (c, t + dt) in later:
                moved[dt] += 1
                later.remove((c, t + dt))
                break
        else:
            missed.append((c, t))
    return {
        "reference": len(first),
        "optimized": len(second),
        "same_class_and_time": exact,
        "shift_ms": dict(moved),
        "reference_only": len(missed),
        "optimized_only": len(later),
        "ordered_classes_equal": [c for c, _ in first] == [c for c, _ in second],
    }


def main():
    net = engine.load()
    settings = load_head()
    source, warm = sample(100)
    cache = CachedEncoder(net)
    runs = {}
    for key, path in (("reference", None), ("optimized", cache)):

        def create(path=path):
            return Detector(net, None, settings, "head", path)

        timing, events = time_stream(create, source, warm)
        if not all(i < j for (_, i), (_, j) in itertools.pairwise(events)):
            raise ValueError("Unexpected event clock")
        runs[key] = dict(timing=timing, events=events)
    runs["comparison"] = changes(runs["reference"]["events"], runs["optimized"]["events"])
    if runs["reference"]["timing"]["steps"] != len(source) // 1280 or not np.isfinite(source).all():
        raise ValueError("Invalid reference replay")
    write(ROOT / "continuous-qa.json", runs)
    print("Development stream", runs["comparison"])


if __name__ == "__main__":
    main()
