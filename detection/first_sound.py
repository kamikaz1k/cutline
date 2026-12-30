"""Re-score fixed podcast alerts when the opening phone alone is acceptable.

Never change a prediction or consult the reference to choose a mask. Shift
the output clock only. Report the two scores on the same reference words.
"""

import argparse
from collections import Counter, defaultdict
import math

import numpy as np

from .audit_replay import read, records
from .corpus import ROOT, dataset, digest, write
from .mask500 import POLICY, intersect, load_window
from .phone_alignment import FILE, agrees, anchors
from .score import pair

DELAYS = (99, 100, 250, 500)
MODES = ("stagedtext", "blend", "head", "nemo80fast")
REPORT = ROOT / "first-sound.json"


def cut(window, delay, tick, wait, samples):
    """First editable 20 ms playback block. Time zero for output is 'delay'."""
    if tick is None:
        return None
    if not 0 <= delay <= window.playback or wait < 0 or not math.isfinite(wait) or tick < 0:
        raise ValueError("Invalid time")
    earliest = window.block * math.ceil((tick + wait + window.guard - delay) / window.block)
    start = max(0, tick - window.backward, earliest) * 16
    stop = min(samples, (tick + window.forward) * 16)
    result = (start, stop) if start < stop else None
    if delay == window.playback and result != window.interval(tick, wait, samples):
        raise ValueError("Frozen edit changed")
    return result


def status(span, first, edit):
    """Classify a word in ms against the edit in PCM samples."""
    a, b = span
    if a >= b or (first is not None and not a < first < b):
        raise ValueError("Invalid word or transition")
    word = (16 * a, 16 * b)
    if not intersect(word, edit):
        return "miss"
    left, right = edit
    if right < word[1]:
        return "ending_exposed"
    if left <= word[0]:
        return "full"
    if first is None:
        return "unknown"
    if left <= 16 * first:
        return "first_only"
    return "beyond_first"


def tally(span, first, edit, arrived, delay):
    kind = status(span, first, edit)
    full = int(kind == "full")
    accepted = full + int(kind == "first_only")
    counts = Counter(targets=1, aligned=int(first is not None), accepted=accepted)
    counts[kind] += 1
    if first is None:
        early = late = full
        deadline = span[0]
    else:
        early = int(status(span, max(span[0] + 1, first - 40), edit) in ("full", "first_only"))
        late = int(status(span, min(span[1] - 1, first + 40), edit) in ("full", "first_only"))
        deadline = first
    ideal = int(arrived <= delay + deadline)
    if not (full <= early <= accepted <= late and accepted <= ideal):
        raise ValueError("An edit cannot run before a decision")
    counts.update(minus40=early, plus40=late, ideal=ideal)
    return counts


def aggregate(rows, links, alerts, costs, window):
    out = {delay: defaultdict(Counter) for delay in DELAYS}
    for row in rows:
        if not row["times"]:
            continue
        key = row["id"]
        decisions = pair(row, alerts[key])
        for i, (span, label, (first, context)) in enumerate(
            zip(row["times"], row["labels"], links[key], strict=True)
        ):
            groups = ["all", "initial_f" if label == 1 else "other"]
            if first is not None:
                groups.append("aligned")
            stable = agrees(span, first, context)
            if stable:
                groups.append("consistent")
            tick = decisions.get(i)
            wait = costs[key][tick] if tick is not None else 0
            arrived = tick + wait if tick is not None else math.inf
            for delay in DELAYS:
                edit = cut(window, delay, tick, wait, row["samples"])
                result = tally(span, first, edit, arrived, delay)
                for group in groups:
                    out[delay][group].update(result)
                if stable:
                    out[delay]["context_cut"].update(tally(span, context[1], edit, arrived, delay))
    for buckets in out.values():
        for counts in buckets.values():
            for k in ("full", "miss", "first_only", "ending_exposed", "unknown", "beyond_first"):
                counts.setdefault(k, 0)
            if (
                counts["full"] + counts["first_only"] != counts["accepted"]
                or sum(
                    counts[k]
                    for k in ("accepted", "miss", "ending_exposed", "unknown", "beyond_first")
                )
                != counts["targets"]
            ):
                raise ValueError("Missing target")
    return out


def describe(rows, links):
    lengths = defaultdict(list)
    check = Counter()
    for row in rows:
        if not row["times"]:
            continue
        for span, label, (first, context) in zip(
            row["times"], row["labels"], links[row["id"]], strict=True
        ):
            check["targets"] += 1
            if first is not None:
                check["isolated"] += 1
                for k in ("all", "initial_f" if label == 1 else "other"):
                    lengths[k].append(first - span[0])
            if context is not None:
                check["contextual"] += 1
                if first is not None:
                    lengths["absolute_difference"].append(abs(first - context[1]))
            if agrees(span, first, context):
                check["consistent"] += 1
    q = {
        k: {str(p): float(np.percentile(v, p)) for p in (10, 25, 50, 75, 90)}
        for k, v in lengths.items()
    }
    return dict(counts=check, ms=q)


def score(rows, links, variant):
    folder = ROOT / "replay" / variant / "podcasts"
    masks = read(folder / "mask500.json")
    if masks["source"] != digest(folder / "summary.json") or masks["policy"] != digest(POLICY):
        raise ValueError("Mismatched replay inputs")
    rec, costs, *_ = records(folder, rows)
    policies = {}
    modes = ("student",) if variant == "student" else MODES
    for mode in modes:
        alerts = {r["id"]: r["events"][mode] for r in rec}
        metrics = aggregate(rows, links, alerts, costs, load_window())
        base = metrics[500]["all"]
        expected = masks["policies"][mode]
        if (
            any(base[k] != expected[k] for k in ("full", "targets"))
            or base["miss"] != expected["missed"]
        ):
            raise ValueError("Original coverage failed to reproduce")
        policies[mode] = metrics
        print(
            variant,
            mode,
            "strict / revised",
            [(t, m["all"]["full"], m["all"]["accepted"]) for t, m in metrics.items()],
            flush=True,
        )
    return dict(source=digest(folder / "mask500.json"), policies=policies)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    rows = dataset("test")
    links = anchors(rows)
    data = dict(
        anchors=digest(FILE),
        alignment=describe(rows, links),
        variants={v: score(rows, links, v) for v in ("int4", "teacher", "student")},
    )
    print(data["alignment"])
    write(REPORT, data)


if __name__ == "__main__":
    main()
