"""Separate missing evidence, late input, processing time and edit boundaries.

This is a post hoc accounting of fixed podcast alerts. It never shifts an alert
earlier or reruns the detector. It checks totals against the independent replay.
"""

import argparse
from collections import Counter, defaultdict
import json

from .audit_replay import records
from .corpus import ROOT, dataset, digest, write
from .mask500 import load_window, intersect
from .score import pair


def breakdown(rows, alerts, costs, window):
    reason = Counter(on_time=0, unmatched=0, input_late=0, no_compute_time=0, compute_or_queue=0)
    edit = Counter(full=0, unmatched=0, no_overlap=0, late_start=0, early_stop=0, both=0)
    delays = Counter()
    groups = defaultdict(Counter)
    for row in rows:
        if not row["times"]:
            continue
        key = row["id"]
        match = pair(row, alerts[key])
        for i, (start, stop) in enumerate(row["times"]):
            past = max(t for t in (0, 500, 2000, 4480) if start >= t)
            group = groups[past]
            group["targets"] += 1
            if i not in match:
                reason["unmatched"] += 1
                edit["unmatched"] += 1
                continue
            tick = match[i]
            elapsed = tick - start
            wait = costs[key][tick]
            delays[elapsed] += 1
            if elapsed + wait <= window.playback:
                reason["on_time"] += 1
                group["on_time"] += 1
            elif elapsed > window.playback:
                reason["input_late"] += 1
            elif elapsed == window.playback:
                reason["no_compute_time"] += 1
            else:
                reason["compute_or_queue"] += 1
            word = (start * 16, stop * 16)
            cut = window.interval(tick, wait, row["samples"])
            if not intersect(word, cut):
                edit["no_overlap"] += 1
            elif cut[0] > word[0]:
                edit["both" if cut[1] < word[1] else "late_start"] += 1
            elif cut[1] < word[1]:
                edit["early_stop"] += 1
            else:
                edit["full"] += 1

    return dict(
        deadlines=reason,
        coverage=edit,
        input_ms=dict(sorted(delays.items())),
        prior_audio_ms=dict(sorted(groups.items())),
    )


def run(variant):
    path = ROOT / "replay" / variant / "podcasts"
    rows = dataset("test")
    rec, costs, _, _ = records(path, rows)
    window = load_window()
    summary = json.loads((path / "summary.json").read_text())
    masks = json.loads((path / "mask500.json").read_text())
    if masks["source"] != digest(path / "summary.json"):
        raise ValueError("Policy results have changed")
    report = {}
    for name, item in summary["policies"].items():
        alerts = {r["id"]: r["events"][name] for r in rec}
        info = breakdown(rows, alerts, costs, window)
        reason, edit = info["deadlines"], info["coverage"]
        expected, mask = item["observed"], masks["policies"][name]
        if (
            sum(reason.values()) != expected["timed_targets"]
            or reason["on_time"] != expected["by500"]
            or reason["on_time"] + reason["no_compute_time"] + reason["compute_or_queue"]
            != item["input"]["by500"]
            or reason["input_late"] + item["input"]["by500"] != expected["timed_hits"]
            or edit["full"] != mask["full"]
            or edit["both"] + edit["early_stop"] + edit["late_start"] != mask["partial"]
            or edit["unmatched"] + edit["no_overlap"] != mask["missed"]
        ):
            raise ValueError("Time or masking attribution failed")
        report[name] = info
    write(
        path / "deadline-audit.json",
        dict(source=masks["source"], mask=digest(path / "mask500.json"), policies=report),
    )
    print(variant, "verified", len(report), "policies")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variants", nargs="+", choices=("int4", "teacher", "student", "labels"))
    for variant in p.parse_args().variants:
        run(variant)


if __name__ == "__main__":
    main()
