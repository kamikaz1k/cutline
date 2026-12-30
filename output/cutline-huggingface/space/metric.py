"""Score first-phoneme coverage from decisions. Python 3.10+, standard library.

Give every time in milliseconds relative to the same recording. Run this file
for a purely numerical example. It never loads a model or reads audio.
"""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, isfinite


@dataclass(frozen=True)
class Word:
    label: str
    start: float
    end: float
    first_end: float | None = None  # Missing alignment requires full coverage.


@dataclass(frozen=True)
class Alert:
    label: str
    heard: float  # Last audio available to the detector when it fired.
    wait: float  # Compute time plus outstanding work on earlier input.
    mute_end: float  # Actual end, including causal extensions, on the audio clock.


def queued_waits(service, hop=20):
    """A single FIFO worker. Call once per independent stream."""
    if not isfinite(hop) or hop <= 0:
        raise ValueError("Expected a positive input interval")
    wait = 0.0
    for cost in service:
        if not isfinite(cost) or cost < 0:
            raise ValueError("Invalid processing cost")
        wait = max(0.0, wait - hop) + cost
        yield wait


def cut_start(alert, delay, grid=10, guard=20):
    """Earliest unreleased audio, rounded toward later samples."""
    if grid not in (10, 20) or not all(
        isfinite(x) and x >= 0 for x in (delay, guard, alert.heard, alert.wait, alert.mute_end)
    ):
        raise ValueError("Invalid grid or timing")
    return max(0, ceil((alert.heard + alert.wait + guard - delay) / grid) * grid)


def score(words, alerts, delay, grid=10, guard=20):
    """Match on input time, then score edits. Words must be in onset order.

    The first eligible alert claims the oldest unclaimed word of its class,
    even if its cut misses the deadline. No second chance or incidental credit.
    For a negative clip pass an empty word list. For a positive clip with no
    usable word timing, skip the clip instead of counting it as negative.
    """
    words = list(words)
    if any(b.start < a.start for a, b in pairwise(words)):
        raise ValueError("Words are out of order")
    deadlines = []
    for w in words:
        first = w.start if w.first_end is None else w.first_end
        if not (0 <= w.start <= first < w.end and isfinite(w.end)):
            raise ValueError("Invalid word interval")
        deadlines.append(first)
    edits = []
    claimed = {}
    for alert in sorted(alerts, key=lambda a: a.heard):
        span = (cut_start(alert, delay, grid, guard), alert.mute_end)
        edits.append(span)
        for i, w in enumerate(words):
            if (
                i not in claimed
                and w.label == alert.label
                and w.start <= alert.heard <= w.end + 1000
            ):
                claimed[i] = span
                break
    outcomes = []
    for i, w in enumerate(words):
        left, right = claimed.get(i, (0, 0))
        outcomes.append(
            {
                "matched": i in claimed,
                "on_time": left <= deadlines[i] and right >= w.end,
                "whole": left <= w.start and right >= w.end,
                "fully_audible": all(max(a, w.start) >= min(b, w.end) for a, b in edits),
            }
        )
    return {"words": outcomes, "unmatched_alerts": len(edits) - len(claimed)}


def example():
    word = Word("A", 0, 320, 130)
    fast = Alert("A", 200, 8, 440)
    late = Alert("A", 260, 0, 500)
    assert list(queued_waits([28, 8, 9])) == [28, 16, 9]
    assert [cut_start(a, 100) for a in (fast, late)] == [130, 180]
    assert not score([word], [fast], 100, 20)["words"][0]["on_time"]
    assert score([], [fast, late], 100)["unmatched_alerts"] == 2
    for alarm in (fast, late):
        print("First editable ms", cut_start(alarm, 100), score([word], [alarm], 100))


if __name__ == "__main__":
    example()
