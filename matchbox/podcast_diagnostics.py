"""Explain the 500 ms outcomes without changing decisions or searching presets.

Replay the exact events from the frozen comparison. With unlimited buffering,
the first proposed start can always be used, and every subsequent update
shares that start. Taking the union of final intervals is therefore exact.
This is an upper bound for changing only the playback delay.
"""

from collections import Counter
import hashlib
import json

from .evaluate import overlap, union
from .podcast_report import WORK, live, write

REPORT = WORK / "evaluation"


def uncovered(a, b, spans):
    return b - a - sum(overlap(a, b, start, end) for start, end in spans)


def breakdown(cases, policy):
    counts = Counter(
        matched_full=0,
        deadline_only=0,
        boundary_gap=0,
        unmatched=0,
        unmatched_but_masked=0,
        audio_untouched=0,
        audio_partial=0,
        audio_complete=0,
        clips_with_targets=0,
        clips_all_matched_full=0,
        clips_all_audio_covered=0,
        matched_full_no_deadline=0,
        targets=0,
        target_ms=0,
        leaked_ms=0,
        leaked_ms_no_deadline=0,
        false_masks=0,
        false_ms=0,
    )
    for row in cases:
        targets = row["targets"]
        actual = row["masks_ms"]
        if not targets:
            counts.update(
                false_masks=len(actual), false_ms=sum(b - a for a, b in actual)
            )
            continue
        buffered = union(
            (
                max(0, e["frame"] * 10 - policy["pre_ms"]),
                e["end_frame"] * 10 + policy["post_ms"],
            )
            for e in row["events"]
        )
        matched = set(row["matched"])
        if not matched <= set(range(len(targets))) or len(matched) != len(
            row["matched"]
        ):
            raise ValueError("Invalid matched indices")
        complete = not any(row["leak_ms"])
        counts.update(
            clips_with_targets=1,
            clips_all_matched_full=int(complete and len(matched) == len(targets)),
            clips_all_audio_covered=int(complete),
        )
        for i, ((start, end, _), gap) in enumerate(
            zip(targets, row["leak_ms"], strict=True)
        ):
            remaining = uncovered(start, end, buffered)
            if gap != uncovered(start, end, actual) or not 0 <= remaining <= gap:
                raise ValueError("Reference mask or delay mismatch")
            if i not in matched:
                cause = "unmatched"
                counts["unmatched_but_masked"] += int(gap == 0)
            elif not gap:
                cause = "matched_full"
            elif not remaining:
                cause = "deadline_only"
            else:
                cause = "boundary_gap"
            counts[cause] += 1
            counts[cause + "_leaked_ms"] += gap
            counts.update(
                targets=1,
                target_ms=end - start,
                audio_untouched=int(gap == end - start),
                audio_partial=int(0 < gap < end - start),
                audio_complete=int(gap == 0),
                leaked_ms=gap,
                leaked_ms_no_deadline=remaining,
                matched_full_no_deadline=int(i in matched and not remaining),
            )
    return dict(counts)


def checked(cases, result):
    stats = breakdown(cases, result["policy"])
    actual = result["delays"]["500"]
    for key in ("matched_full", "leaked_ms", "false_masks", "false_ms"):
        if stats[key] != actual.get(key, 0):
            raise ValueError(f"Inconsistent 500 ms metric {key}")
    for key in ("targets", "target_ms"):
        if result[key] != stats[key]:
            raise ValueError(f"Inconsistent reference metric {key}")
    if stats["targets"] - stats["unmatched"] != result["matched"]:
        raise ValueError("Inconsistent event matches")
    if (
        stats["audio_complete"] != actual.get("fully_masked", 0)
        or sum(stats[k] for k in ("audio_complete", "audio_partial", "audio_untouched"))
        != stats["targets"]
    ):
        raise ValueError("Inconsistent audio coverage")
    if (
        result["delays"]["750"].get("matched_full", 0)
        > stats["matched_full_no_deadline"]
    ):
        raise ValueError("Unlimited buffer bound exceeded")
    return stats


def phone_summary(results, stats):
    """Publish only counts and rates from the already checked test traces."""
    from .podcast_eval import display

    def restored(name):
        r = results[name]
        return r | {"delays": {int(k): v for k, v in r["delays"].items()}}

    preview = restored("candidate")
    result = display(preview, restored("candidate_quiet"))
    for k in (
        "unmatched",
        "boundary_gap",
        "deadline_only",
        "unmatched_but_masked",
        "audio_complete",
        "audio_partial",
        "audio_untouched",
    ):
        result[k] = stats[k]
    for ms in (350, 400, 450, 600):
        summary = preview["delays"][ms]
        result[f"full_{ms}"] = summary.get("matched_full", 0)
        result[f"audio_{ms}"] = summary["target_audio_covered"]
    result["hard_false"] = preview["near_miss_controls"]["false_per_hour"]
    return result


def main():
    source = (REPORT / "results.json").read_bytes()
    results = json.loads(source)
    if (
        hashlib.sha256((WORK / "validation/selection.json").read_bytes()).hexdigest()
        != results["selection"]
    ):
        raise ValueError("Selection differs from evaluated weights and policies")
    rows = {}
    for name, result in results["results"].items():
        cases = json.loads((REPORT / (name + "-cases.json")).read_text())
        stats = checked(cases, result)
        rows[name] = stats
        print(
            name,
            {
                k: stats[k]
                for k in ("matched_full", "deadline_only", "boundary_gap", "unmatched")
            },
        )
    write(
        REPORT / "timing-breakdown.json",
        dict(
            results_sha256=hashlib.sha256(source).hexdigest(),
            delay_ms=500,
            results=rows,
        ),
    )
    live(candidate=phone_summary(results["results"], rows["candidate"]))


if __name__ == "__main__":
    main()
