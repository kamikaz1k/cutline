"""Prepare the independent DataHive conversation sample for testing only.

Use supplier word times, with no ASR adjustment by the model under test.
Exclude complete calls if a target has no word timestamps. Preserve both
channels on disk. Downmix only in memory in the evaluation loader.
"""

import json
import re
import subprocess
from pathlib import Path

import soundfile as sf

DATA = Path("artifacts/matchbox")
HERE = DATA / "public/datahive"
URL = "https://huggingface.co/datasets/datahiveai/en-us-conversations-sample/resolve/25b2acb386968b67b373c663d537a8fc527a3a52/preview"


def fetch(name):
    dest = HERE / name
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "180", f"{URL}/{name}", "-o", str(tmp)],
            check=True,
        )
        tmp.replace(dest)
    return dest


def main():
    from matchbox.vocabulary import LABEL

    HERE.mkdir(parents=True, exist_ok=True)
    out = DATA / "calls/test"
    out.mkdir(parents=True, exist_ok=True)
    total = included = clean = targets = 0
    for raw in fetch("metadata.jsonl").read_text().splitlines():
        row = json.loads(raw)
        name = row["file_name"]
        if not re.fullmatch(r"en_\d{6}\.ogg", name):
            raise ValueError("Unexpected audio path")
        expected = [e for e in row["expletives"] if e["word"] in LABEL]
        if any(e["word_start"] is None or e["word_end"] is None for e in expected):
            print("No word times, excluding whole call", name, flush=True)
            continue
        path = fetch(name)
        meta = sf.info(path)
        if abs(meta.duration - row["duration_seconds"]) > 0.1 or meta.channels != 2:
            raise ValueError(f"Invalid recording {name}, {meta}")
        # Whole calls, including silence, no context resets at arbitrary
        # boundaries. Score batches only split after feature extraction.
        events = [dict(word=e["word"], start=e["word_start"], end=e["word_end"]) for e in expected]
        data = dict(
            source="DataHive",
            kind="calls",
            speaker=None,
            split="test",
            case=path.stem,
            alignment="supplier-forced",
            events=events,
            seconds=meta.duration,
            audio="../../public/datahive/" + name,
        )
        (out / (path.stem + ".json")).write_text(json.dumps(data) + "\n")
        included += 1
        total += meta.duration
        clean += meta.duration if not expected else 0
        targets += len(events)
        print(
            included,
            "calls",
            round(total / 3600, 3),
            "hours",
            round(clean / 3600, 3),
            "negative hours",
            targets,
            "timed targets",
            flush=True,
        )


if __name__ == "__main__":
    main()
