"""Audit a sealed subset without running inference or changing the full replay."""

import argparse
import csv

import numpy as np

from .audit_replay import check_costs
from .earlybird_corpus import MANIFEST, NEMO, TARGET, digest, manifest, write
from .earlybird_eval import evaluate, read
from .earlybird_metrics import BUDGETS, differences
from .earlybird_stream import Alerts, verify
from .mask500 import load_window
from .phone_alignment import anchors
from .tokens import steps


def collect(folder, labels, selected, lookup):
    inputs = folder / "inputs.json"
    measured = {k: {} for k in labels}
    waits = {}
    for path in sorted(folder.glob("live-*.json")):
        summary = read(path)
        times = path.with_suffix(".npy")
        assert summary["timing"] == digest(times)
        if "earlybird" in labels:
            assert summary["inputs"] == digest(inputs)
        costs = np.load(times, allow_pickle=False)
        offset = 0
        for record in summary["rows"]:
            key = record["id"]
            row = lookup[key]
            n = steps(row["samples"])
            if key in selected:
                assert key not in waits
                waits[key], _ = check_costs(row, record, costs[offset : offset + n])
                for name in labels:
                    measured[name][key] = record["events"][name]
                if "earlybird" in labels:
                    rule = Alerts()
                    assert measured["earlybird"][key] == [
                        [label, t]
                        for t, updates in record["evidence"]
                        for label, _, _ in rule.push(updates, t)
                    ]
            offset += n
        assert offset == len(costs)
        if len(waits) == len(selected):
            break
    assert set(waits) == selected
    return measured, waits


def snapshot(n):
    rows, order = manifest()
    links = anchors(rows)
    info = read(TARGET / "inputs.json")
    assert info["weights"] == verify() and info["manifest"] == digest(MANIFEST)
    assert info["order"] == order == read(NEMO / "inputs.json")["order"]
    assert 0 < n <= read(TARGET / "progress.json")["clips"]
    lookup = {r["id"]: r for r in rows}
    picked = rows[:n]
    selected = {r["id"] for r in picked}
    eb, ew = collect(TARGET, ["earlybird"], selected, lookup)
    nm, nw = collect(NEMO, ["stagedtext", "nemo80fast"], selected, lookup)
    window = load_window()
    report = {
        "clips": n,
        "totalClips": len(rows),
        "prefix": True,
        "order": order,
        "ordinaryClips": sum(r["kind"] == "ordinary" for r in picked),
        "similarClips": sum(r["kind"] == "confusable" for r in picked),
        "budgets": {ms: {"methods": {}} for ms in BUDGETS},
    }
    details = {}
    dest = TARGET / f"prefix-{n}"
    dest.mkdir(exist_ok=True)
    for name, alerts, costs in [
        ("earlybird", eb["earlybird"], ew),
        ("nemotron", nm["stagedtext"], nw),
        ("nemotronText", nm["nemo80fast"], nw),
    ]:
        score, detail = evaluate(picked, links, alerts, costs, window)
        details[name] = detail
        for ms in BUDGETS:
            report["budgets"][ms]["methods"][name] = score[ms]
            m, d = score[ms]["matching"], score[ms]["detector"]
            print(
                name,
                ms,
                m["full"],
                m["accepted"],
                "/",
                m["targets"],
                "ordinary",
                d["clean_alarms"],
                d["clean_hours"],
                "similar",
                d["near_alarms"],
                d["near_hours"],
                flush=True,
            )
    with (dest / "pairs.csv").open("w", newline="") as f:
        writer = None
        for ms in BUDGETS:
            report["budgets"][ms]["paired"] = differences(
                details["earlybird"][ms], details["nemotron"][ms]
            )
            for group in zip(*(details[k][ms] for k in details), strict=True):
                r = {"budget": ms}
                for model, record in zip(details, group, strict=True):
                    r.update({model + "_" + key: v for key, v in record.items()})
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
    write(dest / "report.json", report)
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", type=int)
    snapshot(parser.parse_args().clips)
