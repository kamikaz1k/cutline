"""A deterministic, mixed-voice listening example. No recorded human speech."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .data import read
from .vocabulary import RATE


def make_demo(root, dest):
    # Positive and confusable prompts across both synthesis engines.
    files = [
        "kokoro/test/af_sarah-00000",
        "expressive/test/qwen-12-0",
        "kokoro/test/am_michael-00002",
        "expressive/test/qwen-02-0",
        "kokoro/test/bf_isabella-00010",
        "expressive/test/qwen-08-2",
        "kokoro/test/bm_george-00003",
        "expressive/test/qwen-15-1",
    ]
    pcm, entries = [], []
    position = 0.0
    for request in files:
        row = json.loads((root / (request + ".json")).read_text())
        audio = read(root / (request + ".wav"))
        entries.append(
            dict(
                source=request,
                start=position,
                text=row["text"],
                events=[
                    dict(word=e["word"], start=e["start"] + position, end=e["end"] + position)
                    for e in row["events"]
                ],
            )
        )
        pcm.extend([audio, np.zeros(3200, np.float32)])
        position += (len(audio) + 3200) / RATE
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, np.concatenate(pcm), RATE, subtype="PCM_16")
    dest.with_suffix(".json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/matchbox"))
    p.add_argument("--dest", type=Path, default=Path("apple/Assets/Example.wav"))
    a = p.parse_args()
    make_demo(a.root, a.dest)
