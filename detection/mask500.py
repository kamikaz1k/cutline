"""Fixed-delay rendering check. No reference timings enter a test-time edit."""

from collections import Counter
from dataclasses import asdict, dataclass
import argparse
import json
import math

import numpy as np

from .corpus import ROOT, dataset, digest, write
from .score import pair, predictions, output_path

POLICY = ROOT / "mask500-dev.json"


@dataclass(frozen=True)
class Window:
    backward: int
    forward: int
    playback: int = 500
    block: int = 20
    guard: int = 20

    def __post_init__(self):
        if (
            self.playback != 500
            or self.block != 20
            or self.guard != 20
            or not 0 < self.backward <= self.playback
            or self.forward < 0
            or self.backward % 20
            or self.forward % 20
        ):
            raise ValueError("Unexpected 500 ms policy")

    def interval(self, tick, wait, samples):
        if wait < 0 or not math.isfinite(wait) or tick < 0:
            raise ValueError("Invalid availability time")
        first = math.ceil((tick + wait + self.guard) / self.block) * self.block - self.playback
        start = max(0, tick - self.backward, first) * 16
        end = min(samples, (tick + self.forward) * 16)
        if start < end:
            return (start, end)


def choose(rows, alerts):
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("Use development data to set the editing window")
    times = []
    for row in rows:
        for i, t in pair(row, alerts[row["id"]]).items():
            start, end = row["times"][i]
            times.append((t - start, end - t))
    if not times:
        raise ValueError("No matched development words")
    left, right = (
        int(max(0, math.ceil(float(t) / 20) + 1) * 20) for t in np.percentile(times, 95, axis=0)
    )
    return Window(min(500, left), right), len(times)


def calibrate():
    path = output_path("dev", "staged")
    window, n = choose(dataset("dev"), predictions(path, "early"))
    rec = dict(
        window=asdict(window), pairs=n, reference=digest(path), inputs=digest(ROOT / "dev.jsonl")
    )
    if POLICY.exists() and json.loads(POLICY.read_text()) != rec:
        raise ValueError("500 ms policy already frozen")
    write(POLICY, rec)
    print(rec)


def load_window():
    rec = json.loads(POLICY.read_text())
    if rec["reference"] != digest(output_path("dev", "staged")) or rec["inputs"] != digest(
        ROOT / "dev.jsonl"
    ):
        raise ValueError("Calibration source changed")
    return Window(**rec["window"])


def union(spans):
    out = []
    for a, b in sorted(s for s in spans if s):
        if b <= a:
            raise ValueError("Empty reference span")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(a, b):
    if not a or not b:
        return 0
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def crops(window, alerts, costs, samples):
    return union(window.interval(t, costs[t], samples) for _, t in alerts)


def analyze(window, rows, alerts, costs):
    counts = Counter()
    for row in rows:
        key = row["id"]
        hits = alerts[key]
        timing = costs[key]
        n = row["samples"]
        spans = crops(window, hits, timing, n)
        duration = sum(b - a for a, b in spans)
        if not row["labels"]:
            tag = "ordinary" if row["kind"] == "ordinary" else "similar"
            counts[tag + "_alarms"] += len(hits)
            counts[tag + "_interruptions"] += len(spans)
            counts[tag + "_removed"] += duration
            counts[tag + "_samples"] += n
            continue
        if not row["times"]:
            counts.update(untimed_clips=1)
            continue
        targets = [(a * 16, b * 16) for a, b in row["times"]]
        known = union(targets)
        overlap = sum(intersect(a, b) for a in spans for b in known)
        counts.update(positive_removed=duration, outside=duration - overlap, positive_clips=1)
        links = pair(row, hits)
        for i, span in enumerate(targets):
            length = span[1] - span[0]
            tick = links.get(i)
            edit = window.interval(tick, timing[tick], n) if tick is not None else None
            hidden = intersect(span, edit)
            counts.update(
                targets=1,
                matched=int(tick is not None),
                full=int(hidden == length),
                partial=int(0 < hidden < length),
                missed=int(not hidden),
                target_samples=length,
                covered_samples=hidden,
            )
    result = dict(counts)
    if counts["full"] + counts["partial"] + counts["missed"] != counts["targets"]:
        raise ValueError("Missing words")
    if counts["targets"]:
        result.update(
            word_audio_covered=counts["covered_samples"] / counts["target_samples"],
            outside_seconds=counts["outside"] / 16000,
            outside_ms_per_target=counts["outside"] / (16 * counts["targets"]),
        )
    for k in ("ordinary", "similar"):
        hours = counts[k + "_samples"] / 57600000
        if hours:
            result[k + "_interruptions_per_hour"] = counts[k + "_interruptions"] / hours
            result[k + "_muted_seconds_per_hour"] = counts[k + "_removed"] / (16000 * hours)
    return result


def evaluate(variant, cohort):
    from .audit_replay import records
    from .field import recordings

    window = load_window()
    rows = recordings(cohort)
    path = ROOT / "replay" / variant / cohort
    summary = json.loads((path / "summary.json").read_text())
    rec, times, _, _ = records(path, rows)
    results = {}
    for k, info in summary["policies"].items():
        y = {r["id"]: r["events"][k] for r in rec}
        r = analyze(window, rows, y, times)
        expected = info["observed"]
        for a, b in (
            ("targets", "timed_targets"),
            ("matched", "timed_hits"),
            ("ordinary_alarms", "clean_alarms"),
        ):
            if r.get(a, 0) != expected[b]:
                raise ValueError("Mismatch against recorded decisions")
        if r.get("full", 0) > expected["by500"]:
            raise ValueError("Edited a word that already played")
        results[k] = r
        print(
            variant,
            cohort,
            k,
            "full, part, exposed",
            r.get("full", 0),
            r.get("partial", 0),
            r.get("missed", 0),
            "clean s/h",
            round(r.get("ordinary_muted_seconds_per_hour", 0), 2),
        )
    write(
        path / "mask500.json",
        dict(source=digest(path / "summary.json"), policy=digest(POLICY), policies=results),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "variants", nargs="+", choices=("freeze", "teacher", "int4", "student", "labels", "compact")
    )
    p.add_argument(
        "--sets",
        nargs="+",
        default=("podcasts", "calls", "interviews", "cv-adapt", "libri"),
        choices=("podcasts", "calls", "interviews", "cv-adapt", "libri", "check"),
    )
    args = p.parse_args()
    for v in args.variants:
        if v == "freeze":
            calibrate()
        else:
            for cohort in args.sets:
                evaluate(v, cohort)


if __name__ == "__main__":
    main()
