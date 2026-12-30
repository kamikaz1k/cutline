"""Measure gaps in playback that never touch a reference word, after merging."""

from math import isclose

from scripts.student_results import read, sha


def outside(clip, start, end):
    return not any(start < w["b"] and w["a"] < end for w in clip["words"])


def unrelated(clips, stats):
    """Use half-open intervals. Edges on a targeted mute count only in outsideMS."""
    result = []
    total = 0
    span = 0
    for clip in clips:
        stop = -1
        for a, b in clip["cuts"]:
            if not 0 <= a < b or a <= stop:
                raise ValueError("Out of order or unmerged audio cuts")
            stop = b
            total += 1
            span += b - a
            if outside(clip, a, b):
                result.append(b - a)
    if (
        stats["edits"] != total
        or not isclose(span, sum(row["removed"] for row in clips))
        or sum(result) > stats["outsideMS"] + 0.001
    ):
        raise ValueError("Merged edits do not add up")
    return {"cuts": len(result), "durationMS": sum(result)}


def exclusive(first, second):
    """Which unrelated gaps in the first version play through in the second?"""
    only = fewer = tied = 0
    for left, right in zip(first, second, strict=True):
        for key in ("id", "shift", "samples", "group"):
            if left[key] != right[key]:
                raise ValueError("Different recordings or offsets")
        times = [[(w["a"], w["b"]) for w in r["words"]] for r in (left, right)]
        if times[0] != times[1]:
            raise ValueError("Different reference words")
        a, b = (
            [(lo, hi) for lo, hi in r["cuts"] if outside(r, lo, hi)]
            for r in (left, right)
        )
        fewer += len(a) < len(b)
        tied += len(a) == len(b)
        # Compare against *all* mutes in the other recording. Do not assume that
        # pairs of overlapping edits align one to one, or have the same length.
        only += sum(
            not any(lo < end and start < hi for start, end in right["cuts"])
            for lo, hi in a
        )
    return {"unique": only, "fewer": fewer, "ties": tied, "clips": len(first)}


def speaker_pairs(playback, cells):
    """Anonymous totals for each set of repeated conversation partners."""
    by_id = {}
    names = list(playback)
    for clips in zip(*playback.values(), strict=True):
        ref = clips[0]
        item = by_id.setdefault(ref["group"], {"n": 0, "samples": 0})
        item["n"] += len(ref["words"])
        item["samples"] += ref["samples"]
        for name, clip in zip(names, clips, strict=True):
            if any(ref[k] != clip[k] for k in ("id", "samples", "group", "shift")):
                raise ValueError("Unpaired conversation")
            for a, b in zip(ref["words"], clip["words"], strict=True):
                if any(a[k] != b[k] for k in ("index", "word", "a", "p", "b")):
                    raise ValueError("Unpaired conversation labels")
            scores = item.setdefault(name, {"accepted": 0, "extra": 0})
            scores["accepted"] += sum(w["accepted"] for w in clip["words"])
            scores["extra"] += len(clip["extra"])
    rows = sorted(by_id.values(), key=lambda row: -row["samples"])
    for name in names:
        stats = cells[name]["stats"]
        if (
            sum(row["n"] for row in rows) != stats["n"]
            or not isclose(
                sum(row["samples"] for row in rows) / 57_600_000, stats["hours"]
            )
            or any(
                sum(row[name][k] for row in rows) != stats[k]
                for k in ("accepted", "extra")
            )
        ):
            raise ValueError("Conversation totals do not match the published replay")
    return rows


def attach(base, report):
    """Read only verified clip summaries and attach aggregate counts in memory."""
    folder = base / "fresh/grades"
    for tag in ("long", "ordinary", "confusable"):
        cells = report["cells"][tag + "-500-app"]
        playback = {}
        for method in ("staged", "rapid", "direct", "student"):
            if method not in cells:
                continue
            index = folder / f"{method}-{tag}.json"
            if report["sources"][index.name] != sha(index):
                raise ValueError("Unexpected source index for merged cuts")
            item = read(index)["500"]["app"]
            path = folder / f"{method}-{tag}-500-app.json"
            if item["file"] != path.name or sha(path) != item["sha"]:
                raise ValueError("Changed recording decisions")
            data = read(path)
            stats = cells[method]["stats"]
            if data["stats"] != stats or item["stats"] != stats:
                raise ValueError("Playback summary and decisions differ")
            cells[method]["unrelated"] = unrelated(data["clips"], stats)
            if tag == "long" or method in ("staged", "rapid"):
                playback[method] = data["clips"]
        if tag == "long":
            report["conversationPairs"] = speaker_pairs(playback, cells)
        for name, alt in (("staged", "rapid"), ("rapid", "staged")):
            more = exclusive(playback[name], playback[alt])
            cells[name]["unrelated"].update(more)
