"""Import locally reviewed short speech clips with explicit word boundaries.

One JSON object per line. See docs/MATCHBOX.md for the schema. All paths are
relative to the manifest. Split by recording and by each person present.
Never include reviewed clips in player assets.
"""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .corpora import BASE, write_row
from .vocabulary import LABEL, RATE


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Provide a nonempty recording and speaker ID")
    return hashlib.sha256(value.strip().casefold().encode()).hexdigest()


def audio_clip(base, file):
    path = (base / file).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("Keep audio under the manifest directory")
    with sf.SoundFile(path) as f:
        if not 0 < len(f) <= 120 * f.samplerate:
            raise ValueError("The native replay tool expects clips up to 120 seconds")
        audio = f.read(dtype="float32", always_2d=True).mean(1)
        if f.samplerate != RATE:
            audio = resample_poly(audio, RATE, f.samplerate)
    if not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Empty or invalid audio")
    # Use one canonical PCM representation for deduplication and training.
    return np.floor(np.clip(audio.astype(np.float64) * 32768, -32768, 32767)).astype("<i2")


def boundaries(raw, count):
    if not isinstance(raw, list):
        raise ValueError("Supply a list of events, including [] for a reviewed clean clip")
    labels = []
    previous = 0
    for event in raw:
        word = event["word"].lower()
        a, b = float(event["start"]), float(event["end"])
        if word not in LABEL:
            raise ValueError("Unsupported target word")
        if not previous <= a < b <= count / RATE or not (
            round(100 * a) < round(100 * b) <= math.ceil(count / 160)
            and round(1000 * a) < round(1000 * b)
        ):
            raise ValueError("Word times must be ordered, separate, in seconds, and inside the clip")
        previous = b
        labels.append(dict(word=word, start=a, end=b))
    return labels


def prepare(manifest, out):
    if out.exists():
        raise FileExistsError("Choose a new output directory for each reviewed batch")
    out.parent.mkdir(parents=True, exist_ok=True)
    speakers, recordings, seen = {}, {}, set()
    summary = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "batch"
        with manifest.open() as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    split = row["split"]
                    if split not in ("train", "dev", "test"):
                        raise ValueError("Use train, dev or test")
                    if not isinstance(row["speakers"], list) or not row["speakers"]:
                        raise ValueError("List every speaker")
                    group = sorted({identifier(x) for x in row["speakers"]})
                    recording = identifier(row["recording"])
                    if recordings.setdefault(recording, split) != split:
                        raise ValueError("Recording spans multiple splits")
                    if any(speakers.setdefault(key, split) != split for key in group):
                        raise ValueError("Speaker spans multiple splits")
                    pcm = audio_clip(manifest.parent, row["audio"])
                    digest = hashlib.sha256(pcm.tobytes()).hexdigest()
                    if digest in seen:
                        raise ValueError("Duplicate decoded audio")
                    seen.add(digest)
                    labels = boundaries(row.get("events"), len(pcm))
                    item = dict(
                        source="reviewed",
                        speaker="reviewed-" + group[0],
                        speakers=group,
                        recording=recording,
                        kind="speech",
                        alignment="manual",
                        events=labels,
                    )
                    write_row(stage / split, "reviewed-" + digest, item, pcm)
                    stats = summary.setdefault(split, dict(clips=0, targets=0, clean_clips=0))
                    stats["clips"] += 1
                    stats["targets"] += len(labels)
                    stats["clean_clips"] += int(not labels)
                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    OSError,
                    RuntimeError,
                ) as error:
                    raise ValueError(f"Manifest line {number} failed. {error}") from error
        if not summary:
            raise ValueError("No clips in manifest")
        (stage / "counts.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=BASE / "reviewed")
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.out), indent=2))
