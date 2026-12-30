"""Assemble a separate research player. Only the synthetic example is included."""

import argparse
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
from zipfile import ZIP_DEFLATED, ZipFile

from .nv_transfer import BASE

SOURCE = Path("apple")
ROOT = BASE.parent / "Cutline-Podcasts"
FROZEN = BASE / "validation/selection.json"
PACKAGE = Path("models/matchbox/podcast-detector.pt")
PBX = "Cutline.xcodeproj/project.pbxproj"
SOURCE_FILES = (
    PBX,
    "Cutline.xcodeproj/xcshareddata/xcschemes/Cutline.xcscheme",
    "App/Cutline.swift",
    "App/Player.swift",
    "Shared/Detector.swift",
    "Shared/Media.swift",
    "CLI/Benchmark.swift",
    "CLI/Stream.swift",
    "CLI/Render.swift",
    "CLI/Plan.swift",
    "Assets.xcassets/Contents.json",
    "Assets.xcassets/AppIcon.appiconset/Contents.json",
    "Assets.xcassets/AppIcon.appiconset/Cutline.png",
    "Assets/Example.json",
    "Assets/Example.wav",
)
MODEL_FILES = (
    "Assets/Redactor.mlpackage/Manifest.json",
    "Assets/Redactor.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "Assets/Redactor.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    "Assets/MFCC.bin",
)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_code():
    """Pin the code needed to repeat this local experiment, separate from the player."""
    selected = set()
    for pattern in (
        "README.md",
        "docs/EXPERIMENT_JOURNAL.md",
        "matchbox/*.py",
        "matchbox/*requirements.txt",
        "matchbox/tests/*.py",
        "matchbox/tests/*.test.js",
        "detection/*.py",
        "detection/*requirements.txt",
        "detection/tests/*.py",
        "docs/DETECTION*.md",
        "docs/LATENCY.md",
        "scripts/*.py",
        "scripts/nv_assets.json",
        "scripts/nv_dashboard.html",
        "scripts/*matchbox.sh",
        "scripts/train_podcast.sh",
        "scripts/detect.sh",
        "scripts/monitor_podcast.command",
        "scripts/build_bench.sh",
        "docs/PODCAST*.md",
        "docs/MATCHBOX*.md",
    ):
        selected.update(Path(".").glob(pattern))
    selected.update(SOURCE / f for f in (*SOURCE_FILES, *MODEL_FILES, "README.md"))
    for path in selected:
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(Path.cwd())
        ):
            raise ValueError(f"Unexpected training source {path}")
    software = dict(
        python=platform.python_version(),
        macOS=platform.mac_ver()[0],
        architecture=platform.machine(),
        packages=dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    )
    dest = BASE / "training-code.zip"
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(selected):
            z.write(p, p.as_posix())
        z.writestr("environment.json", json.dumps(software, indent=2) + "\n")
    with ZipFile(temp) as z:
        expected = {p.as_posix() for p in selected} | {"environment.json"}
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("Training source archive failed verification")
        if any(z.read(p.as_posix()) != p.read_bytes() for p in selected):
            raise ValueError("Training code changed during copy")
    temp.replace(dest)
    print(dest, len(selected), "source files", fingerprint(dest))


def load(path):
    return json.loads(path.read_text())


def material(file):
    path = SOURCE / file
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link {path}")
    if file == PBX:
        s = path.read_text()
        for old, new in (
            ("local.research.Cutline;", "local.research.CutlinePodcasts;"),
            ("MARKETING_VERSION = 0.1;", "MARKETING_VERSION = 0.2;"),
            ("CURRENT_PROJECT_VERSION = 1;", "CURRENT_PROJECT_VERSION = 2;"),
            (
                "GENERATE_INFOPLIST_FILE = YES;",
                'GENERATE_INFOPLIST_FILE = YES;\n                INFOPLIST_KEY_CFBundleDisplayName = "Cutline Lab";',
            ),
        ):
            if s.count(old) != 2:
                raise ValueError("Check Xcode project changes before copying")
            s = s.replace(old, new)
        return s.encode()
    if file == "App/Cutline.swift":
        return (
            path.read_text()
            .replace(
                "Audio stays on this device. Research preview only.",
                "Audio stays on this device. Podcast model · research preview.",
            )
            .encode()
        )
    return path.read_bytes()


def prepare():
    if not FROZEN.is_file():
        raise ValueError("Freeze the development selection first")
    for name in SOURCE_FILES:
        dest = ROOT / name
        data = material(name)
        if dest.is_symlink() or (dest.exists() and data != dest.read_bytes()):
            raise ValueError(f"Existing file differs from reference source: {dest}")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    print(ROOT / "Cutline.xcodeproj")


def verify_replay(replay, reference, test_items):
    """Check the denominators, keeping real Core ML differences visible."""
    primary = replay["podcast_primary"]
    extra = replay["podcast_extra_controls"]
    if (
        replay["podcast"]["clips"] != test_items
        or primary["clips"] + extra["clips"] != test_items
        or primary["clips"] != reference["clips"]
        or primary["paired_clips"] != reference["clips"]
        or primary["identical_masks"] + primary["changed_masks"] != reference["clips"]
        or primary["targets"] != reference["targets"]
        or extra["targets"]
    ):
        raise ValueError("Native replay has missing or unpaired clips")
    fixed = reference["delays"]["500"]
    if (
        primary["reference_false_masks"] != fixed["false_masks"]
        or primary["matched"]
        != reference["matched"] + primary["match_gained"] - primary["match_lost"]
        or primary["matched_full"]
        != fixed["matched_full"] + primary["full_gained"] - primary["full_lost"]
    ):
        raise ValueError("Native replay differs from the supplied reference counts")


def performance():
    selection = load(FROZEN)
    results = load(BASE / "evaluation/results.json")
    if (
        results["selection"] != fingerprint(FROZEN)
        or load(PACKAGE.with_suffix(".json")) != selection
    ):
        raise ValueError("Mismatched test and selection files")
    evaluation = results["results"]
    checkpoint_digest = fingerprint(PACKAGE)
    if evaluation["candidate"]["checkpoint_sha256"] != checkpoint_digest:
        raise ValueError("The test was run with a different checkpoint")
    replay = load(BASE / "native/podcasts.json")
    verify_replay(replay, evaluation["candidate"], results["test_items"])
    diagnostic = load(BASE / "evaluation/timing-breakdown.json")
    if diagnostic["results_sha256"] != fingerprint(BASE / "evaluation/results.json"):
        raise ValueError("Timing diagnostic belongs to a different result")
    heard = load(BASE / "native/listen.json")
    if (
        heard["demo"]
        or set(heard["native_beep"]) != {"original", "candidate"}
        or any(
            r["reference"] != replay["podcast_primary"]["targets"]
            or r["clips"] != diagnostic["results"]["candidate"]["clips_with_targets"]
            or r["still_recognized"] + r["no_longer_recognized"]
            != r["recognized_before"]
            for r in heard["native_beep"].values()
        )
    ):
        raise ValueError("Incomplete before/after recognition check")
    demo = load(BASE / "native/verification.json")
    if load(BASE / "native/Filtered.json")["masks"] != demo["500"]["masks"]:
        raise ValueError("The listening sample and the stream have different masks")
    legacy = load(BASE / "legacy-test/results.json")
    if legacy["sha256"] != checkpoint_digest:
        raise ValueError("Legacy reference used a different checkpoint")
    previous = load(BASE / "native/previous-sets.json")
    if not previous or any(
        v["clips"] != legacy["sets"][name]["preview"]["clips"]
        for name, v in previous.items()
    ):
        raise ValueError("Previous native clips differ from the reference")
    summary = {}
    for tag, row in evaluation.items():
        d = row["delays"]["500"]
        summary[tag] = dict(
            targets=row["targets"],
            matched=row["matched"],
            matched_full=d["matched_full"],
            false_masks=d["false_masks"],
            false_per_hour=d["false_per_hour"],
            clean_hours=row["clean_hours"],
            policy=row["policy"],
        )
    return dict(
        pretrained="NVIDIA MatchboxNet 3x1x64 v2",
        checkpoint=selection["preview"]["model"],
        source_sha256=selection["preview"]["sha256"],
        packaged_sha256=checkpoint_digest,
        selection_sha256=results["selection"],
        model_files={k: fingerprint(ROOT / k) for k in MODEL_FILES},
        delay_ms=500,
        lookahead_frames=selection["preview"]["right"],
        views=selection["preview"]["views"],
        podcast_reference=summary,
        podcast_diagnostic=diagnostic["results"]["candidate"],
        mac_coreml=replay["podcast_primary"],
        mac_extra_controls=replay["podcast_extra_controls"],
        mac_recognizer=heard["native_beep"],
        continuous_calls=load(BASE / "native/live-calls.json"),
        mac_plan=load(BASE / "native/ane-plan.json"),
        mac_paced=load(BASE / "native/paced.json"),
        example=dict(
            targets=demo["reference"]["targets"],
            matched_full=demo["reference"]["delays"]["500"].get("matched_full", 0),
            masks=demo["500"]["masks"],
        ),
    )


def readme(info):
    n = info["mac_coreml"]
    ref = info["podcast_reference"]["original"]
    calls = info["continuous_calls"]
    t = info["mac_paced"]
    example = info["example"]
    times = ", ".join(
        f"{m['startMS'] / 1000:.2f}–{m['endMS'] / 1000:.2f} s" for m in example["masks"]
    )
    prefix, rest = (SOURCE / "README.md").read_text().split("## Known limits", 1)
    credit = rest.split("## Research use", 1)[1].strip()
    prefix = prefix.replace(
        "# Cutline for iPhone", "# Cutline Lab for iPhone · podcast model"
    )
    prefix = prefix.replace(
        "Try 500 ms and 750 ms and compare the beginning of the cut around 8.65 seconds.",
        "Compare 250 ms with 500 ms at 8.61 s. Then try 750 ms on the same example.",
    )
    return (
        prefix
        + f"""## Measured limits

The Swift filter running on the Mac covered {n["matched_full"]} of {n["targets"]} podcast words in full at 500 ms. It made {n["false_masks"]} false cuts in {n["clean_ms"] / 3600000:.2f} hours of randomly sampled clean audio ({n["false_per_hour"]:.2f} per hour). For comparison, the earlier player's reference implementation covered {ref["matched_full"]} of {ref["targets"]} at {ref["false_per_hour"]:.2f} false cuts per hour. These counts use machine labels on sampled speech clips. They cannot predict performance on a specific show. On {calls["hours"]:.2f} hours of continuous calls the native output fully masked {calls["full"]} of {calls["targets"]} marked words.

The six English spellings share five acoustic classes. Nearby speech and other sounds are replaced too. **Reduce false alarms** uses a stricter gate. Expect audible misses in both modes. In the synthetic example the default 500 ms filter covered {example["matched_full"]} of {example["targets"]} marked words. The cut intervals were {times or "empty"}. Both tracks contain explicit language.

### Compare execution on a phone

Use the same file, mode and 500 ms setting for each pass. Record the device, OS version, update count, p95 time, worst time, trigger count and preferred devices in Run details. Compare the default and CPU-only settings after warming up. P95 is the time 95% of updates finish within. A few large spikes can still cause trouble. The app processes a file before playback, so these timings exclude output routing and speaker latency.

The Mac's streaming test used 20 ms input blocks with a 10 ms processing allowance in the queue. For a live source, feed the filter on a separate worker and instrument completion times relative to scheduled playout. Check sustained use on an actual device before drawing conclusions about battery life or thermal stability.

In a paced run on the Mac, {t["over_period"]} of {t["blocks"]} updates took longer than 20 ms. A physical iPhone still needs timing, power and Neural Engine testing. [Performance.json](Performance.json) includes the model fingerprint, policies and counts. The separate bundle identifier lets this version coexist with the original build.

## Research use

{credit}

The additional training data comes from [NaturalVoices VC 870 h](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) by Du and colleagues. Only recordings with [CC BY source tags](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv) were selected. Local processing included segmentation, alignment, filtering and augmentation. [SPARC](https://huggingface.co/datasets/timtsapras23/SPARC) provided recording links to keep known groups together. Its raw speaker descriptors and all human speech stay outside this distribution. Parakeet TDT and Qwen3 ForcedAligner helped check labels. Wav2Vec2 supplied character supervision for training.
"""
    )


def archive():
    prepare()
    perf = performance()
    contents = {
        "Performance.json": json.dumps(perf, indent=2, allow_nan=False) + "\n",
        "README.md": readme(perf),
    }
    for name, body in contents.items():
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f"Link at {path}")
        path.write_text(body)
    include = (*SOURCE_FILES, *MODEL_FILES, *contents)
    zip_path = ROOT.with_suffix(".zip")
    partial = ROOT.with_suffix(".pending")
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name in include:
            path = ROOT / name
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to(ROOT.resolve())
            ):
                raise ValueError(f"Missing or unexpected file {name}")
            z.write(path, ROOT.name + "/" + name)
    with ZipFile(partial) as z:
        expected = {ROOT.name + "/" + name for name in include}
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("Failed player archive integrity check")
        for name in include:
            if z.read(ROOT.name + "/" + name) != (ROOT / name).read_bytes():
                raise ValueError(f"Failed file verification {name}")
    partial.replace(zip_path)
    print(
        zip_path,
        zip_path.stat().st_size,
        "bytes",
        len(include),
        "files",
        fingerprint(zip_path),
    )
    training_code()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        action="store_true",
        help="Verify results and create a self-contained ZIP",
    )
    args = p.parse_args()
    if args.archive:
        archive()
    else:
        prepare()


if __name__ == "__main__":
    main()
