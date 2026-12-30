"""One frozen podcast comparison. No calibration or fitting is allowed here."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import records
from .evaluate import detect, metrics
from .selection import ordered_scores
from .model import restore
from .podcast_report import WORK, live, write
from .podcast_select import BASE, MODELS, VALIDATION, VIEWS, sha
from .stream import Policy

PODCAST = BASE / "podcast"
REPORT = WORK / "evaluation"
DELAYS = (250, 350, 400, 450, 500, 600, 750)
SEED = 5541


def references():
    audit = json.loads((PODCAST / "audit.json").read_text())
    ctc = {}
    for i in audit["parts"]:
        part = json.loads((WORK / f"ctc-{i}.json").read_text())
        if part["plan"] != audit["plan_sha256"]:
            raise ValueError("Stale alignment audit")
        ctc.update(part["ctc"])
    return ctc


def compact(result):
    detail = result["delays"][500]
    return dict(
        targets=result.get("targets", 0),
        matched=result.get("matched", 0),
        full=detail.get("matched_full", 0),
        false=detail.get("false_masks", 0),
        clean_hours=result["clean_hours"],
        false_per_hour=detail.get("false_per_hour"),
        false_seconds=detail.get("false_ms", 0) / 1000,
    )


def display(result, quiet=None):
    """Send comparable aggregate outcomes to the phone. No individual clips."""
    out = compact(result)
    for ms in (250, 500, 750):
        detail = result["delays"][ms]
        out[f"full_{ms}"] = detail.get("matched_full", 0)
        out[f"audio_{ms}"] = detail["target_audio_covered"]
        out[f"false_{ms}"] = detail["false_per_hour"]
    if quiet is not None:
        if result["targets"] != quiet["targets"] or result["clean_hours"] != quiet["clean_hours"]:
            raise ValueError("Preset comparison requires the same test set")
        out["quiet_full"] = quiet["delays"][500].get("matched_full", 0)
        out["quiet_false"] = quiet["delays"][500]["false_per_hour"]
    return out


def alternatives(items, ctc):
    """Score the same clips under two independent word boundary estimates."""
    paired = []
    for row, events in items:
        if not row["events"] or not row["agreement"]:
            continue
        other = ctc.get(row["path"].stem) or []
        if not other or [e["word"] for e in other] != [e["word"] for e in row["events"]]:
            continue
        if any(
            e["alignment_score"] < 0.50 or not 0 <= e["start"] < e["end"] <= row["seconds"]
            for e in other
        ):
            continue
        paired.append((row, events, other))
    return paired


def analyze(items, policy, ctc):
    # The main rate uses the random controls only. Every positive counts.
    primary = [(r, e) for r, e in items if r["kind"] != "confusable"]
    confusable = [(r, e) for r, e in items if r["kind"] == "confusable"]
    cases = []
    result = metrics(primary, policy, delays=DELAYS, cases=cases)
    result["near_miss_controls"] = compact(metrics(confusable, policy, delays=[500]))
    result["subsets"] = {}
    for section, predicate in (
        ("confirmed", lambda r: len(r["events"]) > 0 and r["agreement"]),
        ("disputed", lambda r: len(r["events"]) > 0 and not r["agreement"]),
        ("multiple", lambda r: len(r["events"]) > 1),
        ("within_recording_controls", lambda r: not r["events"] and r["paired"]),
        ("control_only_recordings", lambda r: not r["events"] and not r["paired"]),
    ):
        result["subsets"][section] = compact(
            metrics([(r, ev) for r, ev in primary if predicate(r)], policy, delays=[500])
        )
    paired = alternatives(primary, ctc)
    for mode in ("qwen", "ctc"):
        data = [(r if mode == "qwen" else r | {"events": alt}, events) for r, events, alt in paired]
        result["subsets"]["retimed_" + mode] = compact(metrics(data, policy, delays=[500]))
    by_word = defaultdict(Counter)
    groups = defaultdict(Counter)
    outcomes = {}
    indexed = {c["clip"]: c for c in cases}
    for row, events in primary:
        group = groups[row["speaker"]]
        ident = row["path"].stem
        trace = indexed.get(ident)
        if not row["events"]:
            group.update(clean_seconds=row["seconds"], false=len(trace["masks_ms"]) if trace else 0)
            continue
        if trace is None:
            raise ValueError("Missing trace")
        for i, e in enumerate(row["events"]):
            hit = i in trace["matched"]
            full = hit and trace["leak_ms"][i] == 0
            by_word[e["word"]].update(
                targets=1, matched=int(hit), full=int(full), leak_ms=trace["leak_ms"][i]
            )
            group.update(targets=1, matched=int(hit), full=int(full))
            outcomes[(ident, i)] = full
    if sum(g["full"] for g in groups.values()) != result["delays"][500].get("matched_full", 0):
        raise ValueError("Mismatch in coverage counts")
    if sum(g["false"] for g in groups.values()) != result["delays"][500].get("false_masks", 0):
        raise ValueError("Mismatch in control counts")
    result["per_word"] = by_word
    valid = [g for g in groups.values() if g["targets"]]
    if valid:
        largest = max(valid, key=lambda r: r["targets"])
        rest = sum(g["targets"] for g in valid) - largest["targets"]
        result["by_group"] = dict(
            target_groups=len(valid),
            largest=largest["targets"],
            largest_full=largest["full"],
            equal_weight=float(np.mean([g["full"] / g["targets"] for g in valid])),
            without_largest=(sum(g["full"] for g in valid) - largest["full"]) / rest if rest else None,
        )
    return result, cases, groups, outcomes


def paired_uncertainty(left, right, repeats=10000):
    """Resample whole connected components, preserving paired outcomes."""
    if left.keys() != right.keys():
        raise ValueError("Unpaired evaluation groups")
    keys = sorted(left)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(keys), [1 / len(keys)] * len(keys), size=repeats)

    def ci(x):
        return [round(float(v), 6) for v in np.percentile(x, [2.5, 97.5])]

    out = {"groups": len(keys), "replicates": repeats, "seed": SEED}
    for name, numerator, denominator, scale in (
        ("full_percent", "full", "targets", 100),
        ("false_per_hour", "false", "clean_seconds", 3600),
    ):
        if any(left[k][denominator] != right[k][denominator] for k in keys):
            raise ValueError("Unpaired denominator")
        denom = weights @ np.array([left[k][denominator] for k in keys], float)
        valid = denom > 0

        def rates(data):
            return (
                (weights @ np.array([data[k][numerator] for k in keys], float))[valid]
                * scale
                / denom[valid]
            )

        a, b = rates(left), rates(right)
        if len(a):
            out[name] = dict(first=ci(a), second=ci(b), difference=ci(b - a), retained=int(valid.sum()))
    return out


def compare(first, second):
    left, a = first
    right, b = second
    if a.keys() != b.keys():
        raise ValueError("Unpaired target words")
    return dict(
        gained=sum(not a[k] and b[k] for k in a),
        lost=sum(a[k] and not b[k] for k in a),
        both=sum(a[k] and b[k] for k in a),
        neither=sum(not a[k] and not b[k] for k in a),
        intervals=paired_uncertainty(left, right),
    )


def frozen_settings(candidate):
    selection = json.loads((VALIDATION / "selection.json").read_text())
    for s, expected in selection["manifests"].items():
        if sha(PODCAST / s / "index.jsonl") != expected:
            raise ValueError("Dataset changed after freezing")
    if sha(Path("docs/PODCAST_PROTOCOL.md")) != selection["protocol"]:
        raise ValueError("Scoring protocol changed after freezing")
    if sha(Path("docs/PODCAST_SPLIT_AUDIT.md")) != selection["split_audit"]:
        raise ValueError("Split audit changed after freezing")
    original = MODELS / "detector.pt"
    a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (original, candidate)]
    if a["views"] != VIEWS or b["views"] != VIEWS:
        raise ValueError("Incompatible view count")
    fixed = selection["recalibrated"]
    for packaged, spec in ((a, fixed["preview"]), (b, selection["preview"])):
        source = MODELS / (spec["model"] + ".pt")
        if source.name != packaged["source_checkpoint"] or sha(source) != spec["sha256"]:
            raise ValueError("Training checkpoint differs from validation")
        ref = torch.load(source, map_location="cpu", weights_only=True)
        if any(packaged.get(k) != ref.get(k) for k in ("right", "normalize", "agc", "classes")):
            raise ValueError("Model preprocessing differs from validation")
        for field in ("frontend", "weights"):
            if ref[field].keys() != packaged[field].keys() or any(
                not torch.equal(t, packaged[field][key]) for key, t in ref[field].items()
            ):
                raise ValueError("Packaged tensors differ from validation")
    for tag in ("preview", "quiet"):
        if (
            a["source_digest"] != fixed[tag]["sha256"]
            or b["source_digest"] != selection[tag]["sha256"]
            or b["policies"][tag] != selection[tag]["policy"]
        ):
            raise ValueError("Checkpoint or preset differs from frozen selection")
    return [
        (
            original,
            {
                "original": a["policies"]["preview"],
                "original_quiet": a["policies"]["quiet"],
                "tuned": fixed["preview"]["policy"],
                "tuned_quiet": fixed["quiet"]["policy"],
            },
        ),
        (candidate, {"candidate": b["policies"]["preview"], "candidate_quiet": b["policies"]["quiet"]}),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, default=MODELS / "podcast-detector.pt")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    settings = frozen_settings(args.candidate)
    test = list(records(PODCAST, "test"))
    if not test or any(not r["group_known"] for r in test):
        raise ValueError("Empty or unlinked test set")
    ctc = references()
    summary = {"selection": sha(VALIDATION / "selection.json"), "test_items": len(test), "results": {}}
    paired = {}
    begin = time.monotonic()
    for i, (checkpoint, policies) in enumerate(settings):
        model, front, right = restore(checkpoint, VIEWS)
        predictions = []
        for n, pair in enumerate(ordered_scores(test, model, front, right, args.workers), 1):
            predictions.append(pair)
            if n % 250 == 0 or n == len(test):
                live(evaluation=dict(done=i * len(test) + n, total=2 * len(test)))
                if n % 2000 == 0 or n == len(test):
                    print(checkpoint.name, n, len(test), round(time.monotonic() - begin, 1), flush=True)
        for tag, obj in policies.items():
            policy = Policy(**obj)
            items = [(r, detect(pred, right, policy)) for r, pred in predictions]
            result, cases, groups, words = analyze(items, policy, ctc)
            summary["results"][tag] = dict(checkpoint_sha256=sha(checkpoint), policy=obj, **result)
            paired[tag] = groups, words
            if tag in {"original", "tuned", "candidate"}:
                live(**{tag: display(result)})
            elif tag == "candidate_quiet":
                live(candidate=display(summary["results"]["candidate"], result))
            write(REPORT / f"{tag}-cases.json", cases)
            print(tag, compact(result), flush=True)
    summary["comparisons"] = {k: compare(paired[k], paired["candidate"]) for k in ("original", "tuned")}
    summary["comparisons"]["quiet"] = compare(paired["tuned_quiet"], paired["candidate_quiet"])
    write(REPORT / "results.json", summary)


if __name__ == "__main__":
    main()
