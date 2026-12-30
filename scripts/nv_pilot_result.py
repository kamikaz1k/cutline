"""Compare the early pilot with the original preset on existing development sets."""

import json
from matchbox.podcast_report import live
from .nv_transfer import BASE
from .nv_select import save
from pathlib import Path


def metrics(r):
    data = r["sets"]
    fpr = sum(data[k]["false"] for k in ("libri", "interviews")) / sum(
        data[k]["clean_h"] for k in ("libri", "interviews")
    )
    value = sum(
        data[k]["full"] / data[k]["targets"] * w
        for k, w in (("interviews", 0.50), ("cv-adapt", 0.25), ("kokoro", 0.25))
    )
    return dict(
        targets=data["interviews"]["targets"],
        full=data["interviews"]["full"],
        false_per_hour=fpr,
        comparison_score=value,
    )


def main():
    ref = json.loads(Path("models/matchbox/detector.json").read_text())["preview"]
    source = BASE / "validation/nv-pilot/legacy-grid.json"
    choices = json.loads(source.read_text())
    eligible = [r for r in choices if metrics(r)["false_per_hour"] <= 6]
    selected = max(eligible, key=lambda r: metrics(r)["comparison_score"])
    current = dict(pilot=metrics(selected), reference=metrics(ref))
    first = BASE / "validation/nv-first/legacy-grid.json"
    if first.exists():
        trials = json.loads(first.read_text())
        allowed = [row for row in trials if metrics(row)["false_per_hour"] <= 6]
        current["first"] = metrics(max(allowed, key=lambda row: metrics(row)["comparison_score"]))
    live(**current)
    unchanged = next(r for r in choices if r["policy"] == ref["policy"])
    save(
        BASE / "pilot-result.json",
        (
            json.dumps(dict(unchanged=unchanged, selected=selected, reference=ref), indent=2) + "\n"
        ).encode(),
    )
    print(current)


if __name__ == "__main__":
    main()
