"""Check converted Core ML on labeled test clips, optionally including negatives.

The benchmark pipe accepts memory-only audio. It emits timings and numeric
class IDs. No human audio or transcripts are copied into a deliverable.
"""

import argparse
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

from matchbox.data import records, waveform
from matchbox.evaluate import match, overlap
from matchbox.stream import Event
from matchbox.vocabulary import LABEL

BASE = Path("artifacts/matchbox")


def score(row, report, references=None):
    expected = [
        (round(e["start"] * 1000), round(e["end"] * 1000), LABEL[e["word"]]) for e in row["events"]
    ]
    triggers = [
        Event(e["label"], e["frame"], e["seenMS"], e["score"], e["endFrame"])
        for e in report["events"]
    ]
    matched = match(expected, triggers)
    spans = [(s["startMS"], s["endMS"]) for s in report["masks"]]
    full = {
        i
        for i, (a, b, _) in enumerate(expected)
        if sum(overlap(a, b, c, d) for c, d in spans) == b - a and i in matched
    }
    metrics = dict(
        clips=1,
        targets=len(expected),
        matched=len(matched),
        matched_full=len(full),
        clean_ms=0 if expected else report["durationMS"],
        false_masks=0 if expected else len(spans),
        blocks=report["blocks"],
        over_reserve=report["overReserve"],
        source_ms=report["durationMS"],
        elapsed_ms=report["elapsedMS"],
    )
    if references is not None:
        # Reference output omits clean clips with no events. Keep them in
        # the denominator and compare every positive by its index in the clip.
        other = references.pop(row["path"].stem, {})
        if [tuple(e) for e in other.get("targets", [])] != expected:
            raise ValueError("Reference target mismatch")
        old_spans = [tuple(e) for e in other.get("masks_ms", [])]
        old_matches = set(other.get("matched", []))
        previous = {i for i in old_matches if other["leak_ms"][i] == 0}
        metrics.update(
            paired_clips=1,
            identical_masks=int(old_spans == spans),
            changed_masks=int(old_spans != spans),
            match_gained=len(matched.keys() - old_matches),
            match_lost=len(old_matches - matched.keys()),
            full_gained=len(full - previous),
            full_lost=len(previous - full),
            reference_false_masks=0 if expected else len(old_spans),
        )
    return metrics


def aggregate(group):
    result = dict(group)
    if group["clean_ms"]:
        result["false_per_hour"] = 3600000 * group["false_masks"] / group["clean_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sets",
        nargs="+",
        default=["kokoro", "expressive", "cv-adapt", "conversation", "interviews"],
    )
    parser.add_argument("--out", type=Path, default=BASE / "native/positive-sets.json")
    parser.add_argument("--assets", type=Path, default=Path("apple/Assets"))
    parser.add_argument("--include-clean", action="store_true")
    parser.add_argument(
        "--dashboard", action="store_true", help="Show the secondary speech replay on the monitor"
    )
    parser.add_argument(
        "--reference-cases",
        type=Path,
        help="Compare each primary podcast outcome with the frozen reference",
    )
    args = parser.parse_args()
    if args.dashboard:
        from matchbox.podcast_report import verification

        if not args.include_clean or "podcast" in args.sets:
            parser.error("--dashboard tracks additional speech sets including their clean clips")
        total = sum(1 for s in args.sets for _ in records(BASE / s, "test"))
        completed = 0
        verification(speech_done=0, speech_total=total)
    references = None
    if args.reference_cases:
        if "podcast" not in args.sets or not args.include_clean:
            parser.error("A paired comparison needs --sets podcast --include-clean")
        cases = json.loads(args.reference_cases.read_text())
        references = {r["clip"]: r for r in cases}
        if len(references) != len(cases):
            parser.error("Repeated reference clip")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    summary = {}
    with subprocess.Popen(
        [BASE / "censor-bench", args.assets, "--pipe", "ane"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as pipe:
        try:
            for name in args.sets:
                group = Counter()
                primary, near = Counter(), Counter()
                candidates = list(records(BASE / name, "test"))
                if name == "podcast" and args.include_clean:
                    from matchbox.podcast_report import live

                    live(verification=dict(done=0, total=len(candidates)))
                for index, row in enumerate(candidates, 1):
                    if not row["events"] and not args.include_clean:
                        continue
                    audio = waveform(row).astype("<f4")
                    pipe.stdin.write(struct.pack("<I", len(audio)))
                    pipe.stdin.write(audio.tobytes())
                    pipe.stdin.flush()
                    report = json.loads(pipe.stdout.readline())
                    compare = name == "podcast" and row["kind"] != "confusable"
                    result = score(row, report, references if compare else None)
                    group.update(result)
                    if args.dashboard:
                        completed += 1
                        if completed % 50 == 0 or completed == total:
                            verification(speech_done=completed, speech_total=total)
                    if name == "podcast":
                        (near if row["kind"] == "confusable" else primary).update(result)
                        if args.include_clean and (index % 100 == 0 or index == len(candidates)):
                            live(verification=dict(done=index, total=len(candidates)))
                            if index % 1000 == 0:
                                print(name, index, len(candidates), flush=True)
                assert group["targets"] > 0 or (args.include_clean and group["clean_ms"] > 0)
                summary[name] = aggregate(group)
                if name == "podcast" and args.include_clean:
                    if references:
                        raise ValueError("Unprocessed reference clips")
                    summary["podcast_primary"] = aggregate(primary)
                    summary["podcast_extra_controls"] = aggregate(near)
                    live(
                        native=dict(
                            targets=primary["targets"],
                            full=primary["matched_full"],
                            matched=primary["matched"],
                            false_per_hour=aggregate(primary)["false_per_hour"],
                        )
                    )
                print(name, summary[name], flush=True)
                args.out.write_text(json.dumps(summary, indent=2) + "\n")
            pipe.stdin.close()
            if pipe.wait(timeout=20):
                raise RuntimeError("Native benchmark failed")
        finally:
            if pipe.poll() is None:
                pipe.kill()
                pipe.wait()


if __name__ == "__main__":
    main()
