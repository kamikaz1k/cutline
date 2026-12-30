"""Diagnose differences in the paired serial and batch E02 recording replays.

Re-run only affected sets, without changing a threshold or writing to the traces.
Both gate implementations are checked using the same scores in each direction.
"""

import argparse
from pathlib import Path

import numpy as np

from detection.cadence.policy import Gate
from detection.cadence.realtime import batch_events
from detection.student.fresh_score import FRESH, grade, labels, stats, trace
from detection.student.predict import LOCK
from detection.student.shared import ROOT, digest, read, write
from scripts.student_misses import decisions

OUT = ROOT / "results/stream-audit.json"
TAGS = ("held", "other")
FIELDS = ("n", "accepted", "full", "open", "extra", "edits", "outsideMS", "pastMS")


def signals(output, ms):
    return [[e["label"], e["time"]] for e in output["events"][str(ms)]]


def gates(scores, rule, expected):
    gate = Gate(rule)
    serial = []
    for i, step in enumerate(scores):
        event = gate.step(step, (i + 1) * 20)
        if event:
            serial.append(event)
    if serial != expected or batch_events(scores, rule) != expected:
        raise ValueError("The same scores produced different gate decisions")


def detail(rule, batched, single, batch_events_, serial_events):
    gates(batched, rule, batch_events_)
    gates(single, rule, serial_events)
    margins = []
    for t in sorted({t for _, t in batch_events_ + serial_events}):
        if [c for c, u in batch_events_ if u == t] == [
            c for c, u in serial_events if u == t
        ]:
            continue
        data = {"ms": t}
        for key, series in (("batch", batched), ("serial", single)):
            _, score, choice, times = decisions(series, rule)
            j = t // 20 - 1
            assert times[j] == t
            data[key] = {
                "class": int(choice[j]),
                "distance": float(score[j]) - rule["threshold"],
            }
        margins.append(data)
    return {
        "differentTicks": margins,
        "maxLogitDifference": float(np.max(np.abs(batched - single))),
        "sameGateDecisions": True,
    }


def affected(record):
    s = record["alerts"]
    return bool(s["appEditDiff"] or not (s["serial"] == s["batch"] == s["same"]))


def verify(summary, trial):
    if set(summary) != {tag for tag in TAGS if affected(trial[tag])}:
        raise ValueError("Mismatch in the sets selected for the audit")
    for tag, row in summary.items():
        before = trial[tag]
        if row["samples"] != before["batch"]["app"]["recordings"]:
            raise ValueError("Missing recording")
        if row["edits"] != before["alerts"]["appEditDiff"]:
            raise ValueError("Could not reproduce original edit differences")
        changes = row["changes"]
        if (
            sum(r["batchCuts"] != r["serialCuts"] for r in changes) != row["edits"]
            or len({r["position"] for r in changes}) != len(changes)
            or any(not 0 < r["position"] <= row["samples"] for r in changes)
            or any(not r["sameGateDecisions"] for r in changes)
        ):
            raise ValueError("Inconsistent edit records")
        for mode in ("serial", "batch"):
            expected = before[mode]["app"]
            if row[mode] != {k: expected[k] for k in FIELDS}:
                raise ValueError("Playback totals changed")
        for k in ("serial", "batch", "same"):
            if row["events"][k] != before["alerts"][k]:
                raise ValueError("Event counts changed")


def rerun(trial, tag):
    from detection.bird_live import blocks
    from detection.earlybird_corpus import pcm
    from detection.student.compact import Detector
    from detection.student.serial import Serial
    from detection.tokens import steps

    class Recorder(Serial):
        def reset(self):
            super().reset()
            self.outputs = []

        def push(self, packet):
            event, values = super().push(packet)
            self.outputs.append(values)
            return event, values

    ms = trial["ms"]
    one = Recorder(trial["name"], ms)
    bulk = Detector(trial["name"])
    assert one.pin == bulk.pin == trial["weights"]
    rowset = labels(tag)
    serial_rows, batch_rows, differences = [], [], []
    events = {"batch": 0, "serial": 0, "same": 0}
    edit_count = 0
    for i, row in enumerate(rowset):
        reference = trace(row, "student", 0)
        assert reference["weights"][str(ms)] == one.pin
        output, _ = one.run(row, 0.04)
        left = grade(row, reference, "student", ms, "app")
        right = grade(row, output, "student", ms, "app")
        batch_rows.append(left)
        serial_rows.append(right)
        b = signals(reference, ms)
        a = signals(output, ms)
        events["batch"] += len(b)
        events["serial"] += len(a)
        events["same"] += len({tuple(x) for x in a} & {tuple(x) for x in b})
        edit_count += left["cuts"] != right["cuts"]
        if a != b or left["cuts"] != right["cuts"]:
            audio = pcm(row)
            raw = blocks(audio, steps(len(audio)) * 4, 20)
            batch_scores, _, _ = bulk.read(raw, 0.04)
            serial_scores = np.stack(one.outputs)
            assert batch_scores.shape == serial_scores.shape
            result = detail(one.rule, batch_scores, serial_scores, b, a)
            result.update(
                position=i + 1, batchCuts=left["cuts"], serialCuts=right["cuts"]
            )
            differences.append(result)
            print("Changed", ms, tag, i + 1, result["differentTicks"], flush=True)
        if (i + 1) % 12 == 0 or i + 1 == len(rowset):
            print(ms, tag, i + 1, "/", len(rowset), flush=True)
    result = {
        "samples": len(rowset),
        "edits": edit_count,
        "events": events,
        "changes": differences,
    }
    for label, rows in (("batch", batch_rows), ("serial", serial_rows)):
        summary = stats(rows)
        result[label] = {k: summary[k] for k in FIELDS}
    return result


def main(check=False):
    if digest(LOCK) != LOCK.with_suffix(".sha256").read_text().strip():
        raise ValueError("Different development decisions")
    fingerprint = {"program": digest(Path(__file__)), "selection": digest(LOCK)}
    existing = read(OUT) if check else {}
    report = {}
    for delay, choice in read(LOCK)["primary"].items():
        path = FRESH / f"serial-{choice['name']}-{delay}.json"
        fingerprint[delay] = digest(path)
        trial = read(path)
        if trial["weights"] != read(LOCK)["files"][choice["name"]] or trial[
            "ms"
        ] != int(delay):
            raise ValueError("Different serial study")
        group = (
            existing["results"][delay]
            if check
            else {tag: rerun(trial, tag) for tag in TAGS if affected(trial[tag])}
        )
        verify(group, trial)
        report[delay] = group
    if check:
        if existing["fingerprint"] != fingerprint:
            raise ValueError("Audit is stale")
    else:
        write(OUT, {"fingerprint": fingerprint, "results": report})
    print(
        "Reconciled",
        {k: sum(x["edits"] for x in groups.values()) for k, groups in report.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
