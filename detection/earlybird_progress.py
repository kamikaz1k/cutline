"""Optional aggregate-only updates for the existing private Cutline monitor."""

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from matchbox.podcast_report import publish

REPLAY = Path("artifacts/podcasts/earlybird")


def update(**numbers):
    if not all(type(x) in (int, float) for x in numbers.values()):
        raise TypeError("Only numeric telemetry")
    publish({"evaluation": {"eb_" + k: v for k, v in numbers.items()}}, merge="evaluation")


def paced(log=REPLAY / "test-earlybird.log", stage=1):
    lines = re.findall(r"([\d.]+)s\s+(\d+)/(\d+)\s+[\d.]+%\s+alerts (\d+)", log.read_text())
    if not lines:
        return
    sec, n, total, count = lines[-1]
    update(
        stage=stage,
        done=int(n),
        total=int(total),
        alerts=int(count),
        audio=float(sec),
        stamp=log.stat().st_mtime,
    )


class PrefixScores:
    """Read only already-saved observations. Never set a threshold or discard a clip."""

    def __init__(self, rows, baseline):
        from .phone_alignment import anchors

        self.marks = anchors(rows)
        self.counts = Counter()
        self.times = defaultdict(list)
        # Nemotron used variable-duration shards. Pair by immutable clip ID.
        self.baseline = {
            s["id"]: s
            for path in sorted(baseline.glob("live-*.json"))
            for s in json.loads(path.read_bytes())["rows"]
        }
        assert list(self.baseline) == [r["id"] for r in rows]

    def add(self, batch, new_file):
        from .earlybird_metrics import BUDGETS, targets

        for name, key, samples in (
            ("earlybird", "earlybird", json.loads(new_file.read_bytes())["rows"]),
            ("nemotron", "stagedtext", [self.baseline[r["id"]] for r in batch]),
        ):
            assert [s["id"] for s in samples] == [r["id"] for r in batch]
            events = {s["id"]: s["events"][key] for s in samples}
            costs = {s["id"]: {int(t): dt for t, dt in s["times"].items()} for s in samples}
            for ms in BUDGETS:
                decisions = targets(batch, self.marks, events, costs, ms)
                self.counts[name + f"_{ms}_strict"] += sum(x["full"] for x in decisions)
                self.counts[name + f"_{ms}_first"] += sum(x["accepted"] for x in decisions)
            self.times[name].extend(x["readyMS"] for x in decisions if x["matched"])
            for r in batch:
                self.counts[name + "_" + r["kind"]] += len(events[r["id"]])
        for r in batch:
            self.counts["targets"] += len(r["times"])
            self.counts[r["kind"]] += r["samples"]

    def snapshot(self):
        c = self.counts
        numeric = {"corpus_n": c["targets"]}
        for name in ("earlybird", "nemotron"):
            prefix = "corpus_" + name + "_"
            times = self.times[name]
            numeric[prefix + "hits"] = len(times)
            numeric[prefix + "latency"] = statistics.median(times) if times else 0
            for kind, label in [("ordinary", "false"), ("confusable", "near")]:
                numeric[prefix + label] = (
                    c[name + "_" + kind] * 57_600_000 / c[kind] if c[kind] else 0
                )
            for k, v in c.items():
                if k.startswith(name + "_") and k.endswith(("_first", "_strict")):
                    numeric["corpus_" + k] = v
        return numeric


def corpus(p, preview):
    update(
        stage=3,
        done=p["steps"],
        total=p["totalSteps"],
        batch=p["batches"],
        batches=p["totalBatches"],
        clips=p["clips"],
        totalClips=p["total"],
        alerts=p["alerts"],
        eta=p["etaSeconds"],
        stamp=time.time(),
        **preview.snapshot(),
    )


def results(report, tag):
    x = {}
    for delay, group in report["budgets"].items():
        for engine in ("earlybird", "nemotron"):
            record = group["methods"][engine]
            m = record["matching"]
            key = f"{tag}_{engine}"
            x[tag + "_n"] = m["targets"]
            x[key + "_latency"] = m["readyMS"]["p50"]
            x[key + "_hits"] = m["matched"]
            x[key + f"_{delay}_strict"] = m["full"]
            x[key + f"_{delay}_first"] = m["accepted"]
            if tag == "paired":
                x[key + f"_{delay}_control"] = record["player"]["controlMS"]
                x[key + f"_{delay}_audible"] = sum(
                    r["audibleMS"] for r in record["player"]["details"]
                )
            if tag == "corpus":
                x[key + "_false"] = record["detector"]["clean_rate"]
                x[key + "_near"] = record["detector"]["near_rate"]
    update(**x)


def forecasts(report):
    pred = report["forecasts"]["ready_0.5"]
    methods = report["budgets"]["250"]["methods"]
    update(
        forecast_before=pred["wordsForecast"],
        forecast_n=pred["targets"],
        forecast_heard=methods["earlybird"]["matching"]["accepted"],
        forecast_guess=methods["guess50"]["matching"]["accepted"],
        forecast_extra=methods["guess50"]["player"]["unmatchedAlerts"],
        forecast_baseline=methods["earlybird"]["player"]["unmatchedAlerts"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("paced", "guesses", "paired", "corpus", "forecasts"))
    args = parser.parse_args()
    if args.mode == "paced":
        paced()
    if args.mode == "guesses":
        paced(REPLAY / "test-guesses.log", 2)
    if args.mode == "paired":
        results(json.loads((REPLAY / "test-earlybird.report.json").read_text()), "paired")
    if args.mode == "forecasts":
        forecasts(json.loads((REPLAY / "test-guesses.report.json").read_text()))
    if args.mode == "corpus":
        results(
            json.loads(
                Path("artifacts/detection/replay/earlybird/podcasts/report.json").read_text()
            ),
            "corpus",
        )
        update(stage=4, stamp=time.time())
