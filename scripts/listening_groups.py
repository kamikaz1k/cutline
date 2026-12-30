"""Describe how the app comparison changes with the mix of speaker groups."""

from math import isclose
from statistics import fmean

from scripts.student_results import read, sha


def by_group(clips):
    groups = {}
    for row in clips:
        if row["shift"]:
            raise ValueError("Use only the original playback start")
        words = groups.setdefault(row["group"], {})
        for word in row["words"]:
            key = (
                row["id"],
                word["index"],
                word["word"],
                word["a"],
                word["b"],
                word["p"],
            )
            if key in words:
                raise ValueError("Repeated word")
            words[key] = int(word["accepted"])
    if any(not words for words in groups.values()):
        raise ValueError("Expected a benchmark with at least one target per group")
    return groups


def profile(first, second, pair):
    if first.keys() != second.keys() or any(
        first[k].keys() != second[k].keys() for k in first
    ):
        raise ValueError("Different targets in speaker comparison")
    rows = [
        (len(words), sum(words.values()), sum(second[k].values()))
        for k, words in first.items()
    ]
    rows.sort(key=lambda row: -row[0])
    if len(rows) <= 3 or rows[2][0] <= rows[3][0]:
        raise ValueError("Need three unambiguous largest groups")
    large = rows[:3]
    n, a, b = map(sum, zip(*rows))
    equal = fmean(100 * (l - r) / total for total, l, r in rows)
    weighted = 100 * (a - b) / n
    if (
        pair["groups"] != len(rows)
        or not isclose(equal, pair["onTimePP"]["balanced"], abs_tol=1e-10)
        or not isclose(weighted, pair["onTimePP"]["delta"], abs_tol=1e-10)
        or a - b != pair["gains"] - pair["losses"]
    ):
        raise ValueError("Group results disagree with the paired comparison")
    return {
        "groups": len(rows),
        "n": n,
        "small": sum(t < 5 for t, _, _ in rows),
        "wins": sum(l > r for _, l, r in rows),
        "losses": sum(l < r for _, l, r in rows),
        "tied": sum(l == r for _, l, r in rows),
        "weighted": weighted,
        "equal": equal,
        "large": list(map(sum, zip(*large))),
        "rest": list(map(sum, zip(*rows[3:]))),
        "leave_one": pair["onTimePP"]["leaveOneOut"],
    }


def comparison(base, data, ms, left, right):
    def side(name):
        folder = base / "fresh/grades"
        index = folder / f"{name}-old.json"
        if sha(index) != data["sources"][index.name]:
            raise ValueError("Unexpected benchmark index")
        item = read(index)[str(ms)]["app"]
        path = folder / f"{name}-old-{ms}-app.json"
        if item["file"] != path.name or sha(path) != item["sha"]:
            raise ValueError("Changed benchmark reference")
        details = read(path)
        row = data["cells"][key][name]
        groups = by_group(details["clips"])
        if (
            details["stats"] != row["stats"]
            or item["stats"] != row["stats"]
            or sum(map(len, groups.values())) != row["stats"]["n"]
            or sum(sum(v.values()) for v in groups.values()) != row["stats"]["accepted"]
            or max(map(len, groups.values())) != row["largest"]
        ):
            raise ValueError("Unexpected speaker totals")
        return groups

    key = f"old-{ms}-app"
    return profile(side(left), side(right), data["paired"][key][left + "-" + right])
