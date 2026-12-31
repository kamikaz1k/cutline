"""Validate playback independently. Reference intervals stay on the Mac."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return Path(path).read_text(encoding="utf-8")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def reference(long):
    if long:
        clips = json.loads(read("artifacts/podcasts/paired/test-reference.json"))["clips"]
        labels = [(w["a"], w.get("first") or w["a"], w["b"]) for c in clips for w in c["events"]]
        controls = [(c["a"], c["b"]) for c in clips if c["kind"] != "target"]
        check(len(labels) == 116 and len(controls) == 120, "Wrong long mix")
        return 18516160, labels, controls
    clips = json.loads(read(Path(__file__).with_name("PodcastMix.labels.json")))
    labels = [(round(w["start"] * 1000), round(w["start"] * 1000), round(w["end"] * 1000))
              for c in clips for w in c["events"]]
    controls = [(round(c["start"] * 1000), round(c["end"] * 1000)) for c in clips if not c["events"]]
    check(len(labels) == 8 and len(controls) == 4, "Wrong listening sample")
    return 815520, labels, controls


def measure(stream, long=False, expected=None):
    frames, labels, controls = reference(long)
    check(stream["rate"] == 16000 and stream["frames"] == frames and
          abs(stream["seconds"] - frames / 16000) < .0001, "Incorrect audio duration")
    check(0 < stream["peakBlocks"] <= 25, "Cache limit exceeded")
    segment, = stream["segments"]
    engine = segment["engine"], segment["lookaheadMS"]
    check(engine == expected if expected else engine in [("TinyASR", 2000), ("TinyASR", 3000)],
          "Wrong detector or lookahead")
    check(segment["firstFrame"] == 0 and segment["frames"] == frames, "Frame discontinuity")
    check(0 < segment["startup"] <= stream["elapsed"] < stream["seconds"], "Slower than playback")
    cuts = stream["replacements"]
    check(cuts and all(0 <= a < b <= frames/16 for a, b in cuts), "Missing or invalid cuts")
    check(all(a[1] < b[0] for a, b in zip(cuts, cuts[1:])), "Unmerged cuts")
    whole = sum(any(a <= start and end <= b for a, b in cuts) for start, _, end in labels)
    covered = sum(any(a <= first and end <= b for a, b in cuts) for _, first, end in labels)
    extra = sum(not any(a < end and start < b for start, _, end in labels) for a, b in cuts)
    clean = sum(any(a < end and start < b for a, b in cuts) for start, end in controls)
    clean_ms = sum(max(0, min(end, b)-max(start, a)) for start, end in controls for a, b in cuts)
    allowance = f", {covered}/{len(labels)} with first sound allowed" if long else ""
    print(f"{engine[0]} {engine[1]} ms · {whole}/{len(labels)} whole{allowance}, {extra} unmatched cuts, "
          f"{clean}/{len(controls)} clean clips touched ({clean_ms} ms), {sum(b-a for a,b in cuts)/1000:.2f} s muted, "
          f"{stream['elapsed']:.2f} s elapsed ({stream['seconds']/stream['elapsed']:.1f}x), "
          f"{segment['startup'] * 1000:.0f} ms to first processed block, {frames:,} stereo frames")
    # Public summary only. Do not include per-recording timestamps or device IDs.
    return dict(platform="M1 Max" if long else "iPhone 17 Pro",
                duration_s=f"{frames/16000:.2f}", detector=engine[0], lookahead_ms=engine[1],
                targets=len(labels), whole=whole, first_sound_allowed=covered if long else "",
                clean_clips=len(controls), clean_touched=clean, clean_cut_ms=clean_ms,
                total_cut_ms=sum(b-a for a,b in cuts), unmatched_cuts=extra,
                first_block_ms=round(segment["startup"]*1000),
                scan_s=f"{stream['elapsed']:.2f}", scan_speed=f"{stream['seconds']/stream['elapsed']:.2f}")


def phone(report):
    if report.get("error"):
        raise ValueError(report["error"])
    selected = report["selection"]
    print(f"Cutline Pods {report['version']} build {selected['build']} · "
          f"{selected['detector']} {selected['lookaheadMS']} ms · {selected['sound']}")
    models = {"tiny-3000": ("TinyASR", 3000), "tiny-2000": ("TinyASR", 2000), "staged-500": ("Nemotron", 500)}
    check(set(report["streams"]) == set(models), "Incomplete comparison")
    rows = [measure(report["streams"][key], expected=expected) for key, expected in models.items()]
    marks = report["transport"]
    expected = [
        ("start", "TinyASR", 3000), ("short preview", "TinyASR", 2000),
        ("switch to Nemotron", "Nemotron", 500), ("restore preview", "TinyASR", 2000),
        ("resume at 2x", "TinyASR", 3000), ("seek", "TinyASR", 3000),
        ("background policy", "TinyASR", 3000), ("foreground", "TinyASR", 3000),
        ("end seek", "TinyASR", 3000), ("finished", "TinyASR", 3000),
    ]
    check([(m["action"], m["detector"], m["lookaheadMS"]) for m in marks] == expected, "Transport failed")
    check(abs(marks[-1]["position"] - 50.97) < 0.002, "Wrong final position")
    print(f"{len(marks)} silent player checks passed, ending at {marks[-1]['position']:.2f} s.")
    return rows


def export(folder, output):
    """Combine the same-build Mac passes and the separate on-device sample."""
    data = json.loads(read(folder / "phone-report.json"))
    check(str(data["selection"]["build"]) == "12", "Expected the Build 12 report")
    rows = [measure(json.loads(read(folder / "long-3000.json")), True, ("TinyASR", 3000))]
    for ms in (500, 3000):
        rows.append(measure(json.loads(read(folder / "preview" / f"long-Nemotron-{ms}.json")),
                            True, ("Nemotron", ms)))
    rows.extend(phone(data))
    with output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--export-build12", type=Path, metavar="CSV",
                        help="Read a Build 12 report directory and write six aggregate rows.")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--nemotron-ms", type=int, choices=(500, 2000, 3000))
    args = parser.parse_args()
    if args.export_build12:
        export(args.report, args.export_build12)
        raise SystemExit
    data = json.loads(read(args.report))
    if "streams" in data:
        phone(data)
    else:
        measure(data, args.long, ("Nemotron", args.nemotron_ms) if args.nemotron_ms else None)
