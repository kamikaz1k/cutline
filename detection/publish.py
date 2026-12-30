"""Publish only aggregate curve and replay counts to the local training dashboard."""

import argparse
import json
from matchbox.vocabulary import WORDS
from .corpus import ROOT, digest
from .field import SETS, recordings
from .progress import report
from .tokens import steps

MODELS = (
    "matchbox",
    "head",
    "balanced",
    "strict",
    "combo",
    "assisted",
    "blend",
    "blendtext",
    "staged",
    "stagedtext",
    "labels",
    "student",
    "bplain",
    "bteach",
    "compact",
)


def word_counts(split):
    values = {}
    for mode in MODELS:
        for suffix, tag in [("", "by"), ("-reserve", "r")]:
            path = ROOT / f"score-{mode}-{split}{suffix}.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            for j, w in enumerate(WORDS):
                key = f"{split}_{mode}_w{j}_"
                v = record["word"][w]
                values[key + "count"] = v["targets"]
                values[key + tag] = v.get("by500", 0)
    return values


def stream_counts():
    output = {}
    if (ROOT / "replay/int4/calls/summary.json").is_file():
        # Only anonymous step counts. The dashboard shows an estimate for the
        # next update without treating elapsed time as completed inference.
        for i, record in enumerate(recordings("calls"), 1):
            output[f"call_steps_{i}"] = steps(record["samples"])
    for variant in ("teacher", "labels", "student", "int8", "int4", "compact"):
        for j, cohort in enumerate(SETS, 1):
            source = ROOT / "replay" / variant / cohort / "summary.json"
            if not source.exists():
                continue
            rec = json.loads(source.read_text())
            base = f"replay_{j}_"
            output[base + "clips"] = rec["recordings"]
            output[base + "hours"] = rec["hours"]
            output[base + "steps"] = rec["steps"]
            output[base + variant + "_p95"] = rec["compute_ms"]["95"]
            output[base + variant + "_rtf"] = rec["rtf"]
            # RTF per 80 ms tick counts the padded ticks as audio too. For a
            # collection of short files, report real source seconds per second.
            speed = rec["hours"] * 3600 / (rec["steps"] * 0.08 * rec["rtf"])
            output[base + variant + "_source_speed"] = speed
            startup = source.with_name("read-ahead.json")
            if startup.is_file():
                timing = json.loads(startup.read_text())["first_500_ms"]
                for p in ("50", "95"):
                    output[base + variant + "_prefill" + p] = timing[p]
            masks = source.with_name("mask500.json")
            examples = json.loads(masks.read_text())["policies"] if masks.is_file() else {}
            audit = source.with_name("deadline-audit.json")
            reasons = json.loads(audit.read_text())["policies"] if audit.is_file() else {}
            if cohort == "podcasts" and variant in ("labels", "student", "compact"):
                output[variant + "_rtf"] = rec["rtf"]
                output[variant + "_source_speed"] = speed
                output[variant + "_compute"] = rec["compute_ms"]["95"]
                output[variant + "_over"] = rec["over"]
            for mode, stats in rec["policies"].items():
                key = base + variant + "_" + mode + "_"
                x = stats["observed"]
                if "under100" in x:
                    output[key + "by100"] = x["under100"]
                if mode in reasons:
                    for label, n in reasons[mode]["deadlines"].items():
                        output[key + "reason_" + label] = n
                if mode in examples:
                    for name in ("full", "partial", "missed", "ordinary_muted_seconds_per_hour"):
                        if name in examples[mode]:
                            output[key + name] = examples[mode][name]
                for metric in (
                    "by250",
                    "by350",
                    "by500",
                    "by750",
                    "by1000",
                    "timed_targets",
                    "timed_hits",
                    "clean_rate",
                    "clean_hours",
                    "clean_alarms",
                ):
                    if x.get(metric) is not None:
                        output[key + metric] = x[metric]
                if x["onset_ms"]:
                    output[key + "median"] = x["onset_ms"]["50"]
    return output


def compression_counts():
    output = {}
    selected = ROOT / "compression-choice.json"
    if selected.is_file():
        output["compressed_choice"] = json.loads(selected.read_text())["selected"]
    for bits in (4, 8):
        dev = ROOT / f"compressed-{bits}-dev"
        if (dev / "speed.json").exists():
            bench = json.loads((dev / "speed.json").read_text())["balanced"]
            output[f"compressed_{bits}_p95"] = bench["compute_ms"]["95"]
            output[f"compressed_{bits}_rtf"] = bench["rtf"]
            output[f"compressed_{bits}_over"] = bench["over_step"]
        for split in ("dev", "test"):
            source = ROOT / f"compressed-{bits}-{split}" / "summary.json"
            if not source.exists():
                continue
            record = json.loads(source.read_text())
            output[f"compressed_{bits}_mb"] = record["weights"] / 1e6
            metrics = record["policies"]["balanced"]
            for key in ("by500_reserve", "timed_targets", "clean_rate"):
                output[f"compressed_{bits}_{split}_{key}"] = metrics[key]
    return output


def first_sound_counts():
    file = ROOT / "first-sound.json"
    if not file.is_file():
        return {}
    analysis = json.loads(file.read_text())
    if analysis["anchors"] != digest(ROOT / "phone-anchors.json"):
        raise ValueError("Phoneme reference changed")
    info = analysis["alignment"]["counts"]
    out = {"phone_aligned": info["isolated"], "phone_targets": info["targets"]}
    for model, replay in analysis["variants"].items():
        if replay["source"] != digest(ROOT / "replay" / model / "podcasts/mask500.json"):
            raise ValueError("Phoneme scores belong to another replay")
        for policy, delays in replay["policies"].items():
            key = f"phone_{model}_{policy}_"
            for delay, result in delays.items():
                item = result["all"]
                if (
                    item["full"] + item["first_only"] != item["accepted"]
                    or item["targets"] != info["targets"]
                ):
                    raise ValueError("Invalid first sound counts")
                for name in ("full", "first_only", "accepted", "minus40", "plus40"):
                    out[key + delay + "_" + name] = item[name]
                part = result["initial_f"]
                for name in ("full", "accepted", "targets"):
                    out[key + delay + "_f_" + name] = part[name]
    return out


def playback_counts():
    source = ROOT / "playback-check.json"
    if not source.is_file():
        return {}
    result = json.loads(source.read_text())
    target = ROOT / "replay/int4/podcasts/mask500.json"
    if digest(target) != result["source"]:
        raise ValueError("Audio check belongs to a different edit")
    masks = json.loads(target.read_text())["policies"]
    output = {"playback_complete": 1, "playback_clips": result["clips"]}
    for mode in ("blend", "stagedtext"):
        record = result["modes"][mode]
        if (
            result["clips"] != masks[mode]["positive_clips"]
            or record["reference"] != masks[mode]["targets"]
            or record["edited"] != masks[mode]["positive_removed"]
            or not 0
            <= record["still_recognized"]
            <= record["recognized_before"]
            <= record["reference"]
        ):
            raise ValueError("Invalid playback counts")
        for metric in ("recognized_before", "still_recognized"):
            output[f"playback_{mode}_{metric}"] = record[metric]
    sample = result.get("opening_only_stagedtext", {}).get("250")
    if sample:
        if result.get("phone_anchors") != digest(ROOT / "phone-anchors.json"):
            raise ValueError("Playback check belongs to another phone alignment")
        if not (
            0
            <= sample["still_recognized"]
            <= sample["recognized_before"]
            <= sample["reference"]
            <= result["clips"]
        ):
            raise ValueError("Invalid first-sound playback counts")
        metrics = ("reference", "recognized_before", "still_recognized")
        for metric in metrics:
            output["opening_250_" + metric] = sample[metric]
        initial = result["opening_only_stagedtext"].get("250_f")
        if initial:
            rest = {key: sample[key] - initial[key] for key in metrics}
            for prefix, group in (("f", initial), ("other", rest)):
                if not (
                    0
                    <= group["still_recognized"]
                    <= group["recognized_before"]
                    <= group["reference"]
                ):
                    raise ValueError("Invalid first-sound subgroup")
                for metric in metrics:
                    output[f"opening_250_{prefix}_{metric}"] = group[metric]
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--done", action="store_true")
    args = p.parse_args()
    stats = (
        word_counts("dev")
        | word_counts("test")
        | stream_counts()
        | compression_counts()
        | first_sound_counts()
    )
    if args.done:
        stats.update(playback_counts())
        studies = [
            ROOT / f"score-{key}-test.json" for key in (*MODELS, "nemo80fast", "nemo320fast")
        ]
        studies.append(ROOT / "parakeet-test.json")
        paired = all(
            stats.get(f"replay_{SETS.index(name) + 1}_{variant}_rtf", 0) > 0
            for name in ("podcasts", "calls", "interviews", "cv-adapt", "libri")
            for variant in ("int4", "teacher")
        )
        if not paired or not stats.get("playback_complete") or not all(f.exists() for f in studies):
            p.error("Incomplete comparison")
        stats.update(phase=6, done=len(studies), total=len(studies), eta=0, elapsed=0)
    report(**stats)
    print("Shared", len(stats), "aggregate values")


if __name__ == "__main__":
    main()
