"""Pair frozen streaming outcomes with retrospective localization on other sources."""

from collections import Counter
import argparse

from .audit_replay import read, records
from .corpus import ROOT, write
from .field import recordings
from .offline_field import localized, metrics
from .replay import order_hash
from .score import pair


def compare(rows, rec, costs, offline, mode):
    bins = Counter(both=0, live_only=0, offline_only=0, neither=0, later=0, no_match=0)
    for row, stream, ref in zip(rows, rec, offline, strict=True):
        if row["id"] != stream["id"]:
            raise ValueError("Different recording order")
        matches = pair(row, stream["events"][mode])
        localized_words = localized(row, ref, 500)
        for i, (start, _) in enumerate(row["times"]):
            t = matches.get(i)
            timely = t is not None and t + costs[row["id"]][t] <= start + 500
            found = i in localized_words
            if timely:
                bins["both" if found else "live_only"] += 1
            else:
                bins["offline_only" if found else "neither"] += 1
                bins["no_match" if t is None else "later"] += 1
    return bins


def audit(variant, cohort, mode="stagedtext"):
    root = ROOT / "replay"
    rows = recordings(cohort)
    folder = root / variant / cohort
    cached = root / "offline" / cohort
    if order_hash(rows) != read(cached / "inputs.json")["order"]:
        raise ValueError("Changed offline references")
    offline = []
    for path in sorted(cached.glob("marks-*.json")):
        if len(offline) != int(path.stem.split("-")[1]):
            raise ValueError("Wrong mark offset")
        offline.extend(read(path))
    reference = metrics(rows, offline)
    if reference != read(cached / "summary.json"):
        raise ValueError("Reference counts changed")
    rec, costs, _, _ = records(folder, rows)
    live = read(folder / "summary.json")["policies"][mode]["observed"]
    bins = compare(rows, rec, costs, offline, mode)
    if (
        bins["both"] + bins["live_only"] != live["by500"]
        or bins["both"] + bins["offline_only"] != reference["matched"]
        or bins["later"] + live["by500"] != live["timed_hits"]
        or bins["no_match"] + live["timed_hits"] != reference["targets"]
        or bins["offline_only"] + bins["neither"] != bins["no_match"] + bins["later"]
    ):
        raise ValueError("Inconsistent paired counts")
    rates = read(root / variant / "podcasts" / "audit.json")["policies"][mode]["words"]
    weighted_hits = sum(
        word["targets"] * rates[k].get("by500", 0) / rates[k]["targets"]
        for k, word in reference["words"].items()
    )
    return dict(
        targets=reference["targets"],
        by500=live["by500"],
        offline_localized=reference["matched"],
        comparison=bins,
        hits_if_podcast_word_rates=weighted_hits,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variants", nargs="+", choices=("int4", "teacher"))
    for name in p.parse_args().variants:
        out = {cohort: audit(name, cohort) for cohort in ("calls", "interviews", "cv-adapt")}
        write(ROOT / f"transfer-{name}.json", dict(mode="stagedtext", recordings=out))
        print(name, out)


if __name__ == "__main__":
    main()
