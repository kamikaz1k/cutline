"""Check the effect of earlier speech on frozen detectors at matching audio boundaries.

Both paths end after the last *complete* 80 ms input packet in the isolated
clip. An alert can use its fixed hold but can never consult later packets,
the next clip or end-of-stream silence. The application comparison is unchanged.
"""

import hashlib
import wave
from collections import Counter
from functools import lru_cache

from .context import REFERENCE
from .fresh_score import grade, labels, stats, trace
from .shared import BUDGETS, read


def crop(output, offset, samples, method, ms):
    """Locate an identical segment of a longer causal stream, without resetting its state."""
    assert offset % 80 == 0 and samples > 0 and output["shift"] == 0
    assert 0 <= offset and offset * 16 + samples <= output["samples"]
    limit = (samples // 1280) * 80
    key = method if method in ("staged", "acoustic") else str(ms)
    hop = 20 if method in ("rapid", "student") else 80
    hits = []
    for event in output["events"][key]:
        t = event["time"] - offset
        if 0 < t <= limit:
            keep = (limit - t) // hop
            hits.append(
                {
                    "label": event["label"],
                    "time": t,
                    "active": event.get("active", [])[:keep],
                }
            )
    return {
        "samples": samples,
        "shift": 0,
        "events": {key: hits},
        "packets": limit // 80,
        "extensions": output.get("extensions", {}),
        "activeSeconds": 0,
    }


def index(tag, clips):
    """Check binary sample identity and that the two boundary conditions share a grid."""
    wanted = {row["id"]: row for row in clips}
    lookup = {}
    for parent in read(REFERENCE):
        if parent["tag"] != tag:
            continue
        with wave.open(parent["path"], "rb") as source:
            assert source.getnchannels() == 1 and source.getframerate() == 16000
            assert (
                source.getsampwidth() == 2 and source.getnframes() == parent["samples"]
            )
            for event in parent["original"]:
                ident = event["id"]
                row = wanted[ident]
                off = event["offset"]
                if ident in lookup:
                    assert (
                        lookup[ident][0]["id"] == parent["id"]
                        and lookup[ident][1] == off
                    )
                    continue
                assert off % 80 == 0
                source.setpos(off * 16)
                data = source.readframes(row["samples"])
                assert hashlib.sha256(data).hexdigest() == row["sha256"]
                lookup[ident] = (parent, off)
    assert set(lookup) == set(wanted) and len(wanted) == len(clips)
    return lookup


def check(tag, method, compare):
    clips = labels(tag)
    locations = index(tag, clips)

    @lru_cache(maxsize=19)
    def joined(ident):
        row, _ = locations[ident]
        return trace(row, method, 0)

    values = {ms: ([], []) for ms in ((500,) if method == "direct" else BUDGETS)}
    counts = Counter()
    for row in clips:
        ident = row["id"]
        parent, off = locations[ident]
        isolated = trace(row, method, 0)
        history = joined(parent["original"][0]["id"])
        assert history["id"] == parent["id"] and isolated["engine"] == history["engine"]
        if method in ("direct", "student"):
            assert isolated["weights"] == history["weights"]
        assert isolated.get("extensions") == history.get("extensions")
        for ms, (before, after) in values.items():
            for stream, start, side in ((isolated, 0, before), (history, off, after)):
                events = crop(stream, start, row["samples"], method, ms)
                side.append(grade(row, events, method, ms, "app"))
            if off == 0:
                counts[ms] += 1
                assert before[-1]["cuts"] == after[-1]["cuts"]
    result = {}
    for ms, (a, b) in values.items():
        left = stats(a)
        right = stats(b)
        difference = compare(b, a)
        assert (
            right["accepted"] - left["accepted"]
            == difference["gains"] - difference["losses"]
        )
        result[str(ms)] = dict(
            reset=left["accepted"],
            history=right["accepted"],
            starts=counts[ms],
            n=left["n"],
            **difference,
        )
    return result
