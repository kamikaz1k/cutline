"""Development diagnostics for comparisons at equal fixed service cost."""

import sys
from collections import Counter

import numpy as np

from .bird_data import BUDGETS, PILOT, ROOT, phones, read
from .bird_features import Features
from .bird_policy import Development
from .earlybird_corpus import write
from .earlybird_metrics import differences, summarize, targets


def describe(features, dev, events, links):
    alerts = {r["id"]: events.get(i, []) for i, r in enumerate(dev.rows)}
    times = {key: {t: 8 for _, t in seq} for key, seq in alerts.items()}
    kinds = {
        kind: Counter(c for r in dev.rows if r["kind"] == kind for c, t in alerts[r["id"]])
        for kind in ["ordinary", "confusable"]
    }
    refs = dev.grade(events)
    details = {}
    data = {"alerts": kinds, "scores": {}}
    for ms in BUDGETS:
        stats = targets(features.rows, links, alerts, times, ms)
        row = summarize(stats)
        assert row["accepted"] == refs[str(ms)]
        details[ms] = stats
        data["scores"][ms] = row
    return data, details


def report(runs):
    source = Features("dev", verify=False)
    dev = Development(source)
    marks = phones("dev", dev.rows)
    links = {key: [[v, None] for v in vals] for key, vals in marks.items()}
    original = {v["id"]: v["early"] for v in read(ROOT / "stagedtext-dev.json")}
    ref, items = describe(
        source, dev, {i: original[r["id"]] for i, r in enumerate(dev.rows)}, links
    )
    print("Nemotron", ref["alerts"], flush=True)
    for run in runs:
        folder = PILOT / f"run-{run:02d}"
        selected = read(folder / "selected.json")["20"]
        signals = np.load(folder / "dev.npy", allow_pickle=False, mmap_mode="r")
        events = dev.events(signals, selected["rule"])
        data, evals = describe(source, dev, events, links)
        compared = {ms: differences(evals[ms], items[ms]) for ms in BUDGETS}
        print("Earlybird", run, data["alerts"], flush=True)
        for ms in BUDGETS:
            s = data["scores"][ms]
            print(
                ms,
                s["outcomes"],
                "audible",
                s["audibleMS"],
                "vs",
                ref["scores"][ms]["audibleMS"],
                flush=True,
            )
        write(
            folder / "diagnostics.json", {"reference": ref, "candidate": data, "paired": compared}
        )


if __name__ == "__main__":
    report([int(v) for v in sys.argv[1:]])
