"""Prepare a small, mixed demo from verified, held-out replay logs.

The server resolves only these opaque clip numbers. Source transcripts, paths and
speaker information stay on the Mac. Never derive an alert from an annotation.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import wave

from detection.audit_replay import read, records
from detection.corpus import ROOT, dataset, digest
from detection.mask500 import load_window
from detection.phone_alignment import anchors
from matchbox.vocabulary import LABEL
from scripts.nv_assets import PUBLIC

BUILD = Path("artifacts/audition")
INDEX = BUILD / "index.json"
RATE = 16_000
# Fixed positions in the SHA-pinned test manifest. This is a listening selection,
# deliberately including late triggers, missed endings, repeats and clean controls.
DEMO = (
    318,
    2579,
    193,
    8735,
    1524,
    322,
    8468,
    2709,
    7675,
    8573,
    4552,
    10322,
    9762,
    2311,
    6761,
    3941,
    2066,
    9689,
    9208,
    7009,
    2349,
    9606,
    243,
    8211,
    6807,
    5296,
    8577,
    9201,
    8919,
    2656,
    6372,
    8316,
)
TEST_HASH = "451e0f27c14831590e4af1e87f1ff84ec636661eb23bd55a224d94e2168a295c"
RULES = {
    "int4": ("stagedtext", "blend", "head", "balanced", "strict", "nemo80fast"),
    "teacher": ("stagedtext",),
    "student": ("student",),
}


def streams(variant, events, waits):
    out = {}
    for mode in RULES[variant]:
        name = "fp16" if variant == "teacher" else mode
        out[name] = [[label, tick, waits[tick]] for label, tick in events[mode]]
    return out


def source(row):
    with wave.open(row["path"], "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, RATE):
            raise ValueError("Unexpected clip format")
        pcm = f.readframes(f.getnframes())
    if len(pcm) != 2 * row["samples"] or hashlib.sha256(pcm).hexdigest() != row["sha256"]:
        raise ValueError("Changed recording")
    return pcm


def prepare():
    if digest(ROOT / "test.jsonl") != TEST_HASH or len(DEMO) != len(set(DEMO)):
        raise ValueError("Unrecognized split or repeated clip")
    window = load_window()
    if (window.block, window.guard, window.backward, window.forward) != (20, 20, 500, 240):
        raise ValueError("Unexpected playback rules")
    rows = dataset("test")
    timings = anchors(rows)
    with (PUBLIC / "audio_license.csv").open() as f:
        license_tags = {a.strip(): b.strip() for a, b in list(csv.reader(f))[1:] if a}
    clips = []
    for num, i in enumerate(DEMO, 1):
        row = rows[i]
        if row["split"] != "test" or license_tags[row["recording"]] != "cc-by":
            raise ValueError("Wrong source group")
        source(row)
        if row["words"] != row["offline"]:
            raise ValueError("Review source recognition")
        marks = []
        for w, (start, end), (first, _) in zip(
            row["words"], row["times"], timings.get(row["id"], []), strict=True
        ):
            if not first or not 0 <= start < first < end <= row["samples"] / 16:
                raise ValueError("Missing or invalid phoneme")
            marks.append([start, first, end, LABEL[w]])
        clips.append(
            dict(
                id=f"{num:02}",
                samples=row["samples"],
                marks=marks,
                signals={},
                source=row["id"].replace("MSP-PODCAST_", "").replace("_", " / "),
            )
        )
    for variant in RULES:
        folder = ROOT / "replay" / variant / "podcasts"
        if read(folder / "audit.json")["source"] != digest(folder / "summary.json"):
            raise ValueError("Replay audit changed")
        log, times, *_ = records(folder, rows)
        for clip, i in zip(clips, DEMO, strict=True):
            key = rows[i]["id"]
            if key != log[i]["id"]:
                raise ValueError("Recordings out of order")
            clip["signals"].update(streams(variant, log[i]["events"], times[key]))
    index = dict(version=1, test=TEST_HASH, order=DEMO, clips=clips)
    BUILD.mkdir(parents=True, exist_ok=True)
    pending = INDEX.with_suffix(".pending")
    pending.write_text(json.dumps(index, separators=(",", ":"), allow_nan=False))
    pending.replace(INDEX)
    return index


def load():
    index = read(INDEX)
    if (
        index["test"] != digest(ROOT / "test.jsonl")
        or index["test"] != TEST_HASH
        or index["version"] != 1
        or tuple(index["order"]) != DEMO
    ):
        raise ValueError("Rebuild the local audition index")
    rows = dataset("test")
    samples = {}
    for num, (clip, i) in enumerate(zip(index["clips"], DEMO, strict=True), 1):
        raw = source(rows[i])
        if len(raw) != clip["samples"] * 2 or clip["id"] != f"{num:02}":
            raise ValueError("Wrong source audio")
        samples[clip["id"]] = raw
    return index["clips"], samples


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
    clips, samples = load()
    print(
        "Ready",
        len(clips),
        "clips,",
        sum(map(len, samples.values())) / 32000,
        "seconds,",
        sum(len(c["marks"]) for c in clips),
        "words",
    )
