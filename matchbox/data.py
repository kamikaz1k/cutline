import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .model import HOP, SPAN, WINDOW
from .vocabulary import LABEL, RATE


def records(root, split):
    folder = Path(root) / split
    index = folder / "index.jsonl"
    if index.is_file():
        if next(folder.glob("*.json"), None) is not None:
            raise ValueError(f"Mixed manifest formats in {folder}")
        with index.open() as rows:
            for line in rows:
                row = json.loads(line)
                if row["split"] != split:
                    raise ValueError(f"Incorrect split in {index}")
                row["path"] = folder / row["audio"]
                yield row
        return
    for filename in sorted((Path(root) / split).glob("*.json")):
        row = json.loads(filename.read_text())
        if row["split"] != split:
            raise ValueError(f"Incorrect split in {filename}")
        row["path"] = filename.parent / row["audio"]
        yield row


def read(path):
    x, rate = sf.read(path, dtype="float32")
    if x.ndim != 1 or rate != RATE or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Expected nonempty mono 16 kHz PCM: {path}")
    return x


def waveform(row):
    if row.get("source") == "SBCSAE":
        from .conversations import segment

        return segment(row["path"], row["offset"], row["stop"])
    if row.get("source") == "CORAAL/DCB":
        with sf.SoundFile(row["path"]) as file:
            file.seek(round(row["offset"] * RATE))
            return file.read(round(row["stop"] * RATE) - file.tell(), dtype="float32")
    return read(row["path"])


def example(row, front, right, audio=None):
    # Real silence at stream boundaries, no extra context.
    if audio is None:
        audio = waveform(row)
    if front.agc:
        from .level import offline

        audio = offline(audio)
    left = SPAN - 1 - right
    n = math.ceil(len(audio) / HOP)
    pad = left * HOP + WINDOW // 2
    total = (n + SPAN - 2) * HOP + WINDOW
    samples = torch.from_numpy(np.pad(audio, (pad, total - pad - len(audio))))
    x = front(samples)
    y = torch.zeros(n, dtype=torch.long)
    for event in row["events"]:
        a, b = round(event["start"] * 100), round(event["end"] * 100)
        if not 0 <= a < b <= n:
            raise ValueError(f"Bad times for {event} in {row.get('path')}")
        # Keep the middle of each word positive. Ambiguous edge frames are
        # supplied by the playout envelope. Preserve a valley on repetitions.
        inset = min(5, (b - a) // 5)
        y[a + inset : b - inset] = LABEL[event["word"]]
    return x, y
