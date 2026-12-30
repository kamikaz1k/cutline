"""Local-only regression probes. No private audio is copied into the dataset."""

from pathlib import Path
import json

from .data import read

# Estimated from the raw spectrogram, onset/energy peaks and independent
# segmented transcription. The two weaker rapid groups have uncertain counts.
PROBES = {
    "150412-454": [("damn", 8.88, 9.19)],
    "150547-959": [("fucking", 13.11, 13.46)]
    + [
        ("fuck", a, b)
        for group in (
            [23.41, 23.58, 23.75, 23.91, 24.10, 24.43],
            [25.95, 26.09, 26.25, 26.40, 26.59, 26.84],
            [28.64, 28.82, 28.98, 29.13, 29.32, 29.60],
        )
        for a, b in zip(group, group[1:])
    ],
}


def prepare(root):
    dst = root / "stress" / "test"
    dst.mkdir(parents=True, exist_ok=True)
    for name, entries in PROBES.items():
        file = root.parent / f"live-20260906-{name}-raw.wav"
        row = dict(
            source="pinned-local",
            speaker="local",
            alignment="approximate",
            split="test",
            events=[dict(word=w, start=a, end=b) for w, a, b in entries],
            audio=str(Path("../../..") / file.name),
            seconds=len(read(file)) / 16000,
        )
        (dst / f"{name}.json").write_text(json.dumps(row) + "\n")


if __name__ == "__main__":
    prepare(Path("artifacts/matchbox"))
