"""Read existing evaluation recordings without copying speech or transcripts."""

from pathlib import Path
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from matchbox.vocabulary import LABEL, RATE
from .corpus import dataset, audio

BASE = Path("artifacts/matchbox")
SETS = ("podcasts", "positives", "check", "interviews", "calls", "libri", "cv-adapt")


def recordings(name):
    if name == "check":
        rows = dataset("dev")
        np.random.default_rng(179600).shuffle(rows)
        keep = [r for r in rows if r["samples"] > 24000]
        return [r for r in keep if r["labels"]][:32] + [r for r in keep if not r["labels"]][:32]
    if name == "podcasts":
        return dataset("test")
    if name == "positives":
        return [r for r in dataset("test") if r["labels"]]
    if name not in SETS:
        raise ValueError("Unknown evaluation set")
    base = BASE / name / "test"
    rows = []
    for i, file in enumerate(sorted(base.glob("*.json"))):
        d = json.loads(file.read_text())
        if d["split"] != "test":
            raise ValueError("Unexpected split")
        words = [e["word"] for e in d["events"]]
        times = [[round(e["start"] * 1000), round(e["end"] * 1000)] for e in d["events"]]
        r = dict(
            id=f"{name}-{i:04}",
            speaker=d["speaker"],
            source=d["source"],
            split="test",
            labels=[LABEL[x] for x in words],
            times=times,
            words=words,
            path=base / d["audio"],
            samples=round(d["seconds"] * RATE),
            kind="target" if words else "ordinary",
        )
        if name == "interviews":
            r["start"] = round(d["offset"] * RATE)
            r["samples"] = round(d["stop"] * RATE) - r["start"]
        rows.append(r)
    counts = {
        "calls": (34, 16),
        "interviews": (789, 172),
        "libri": (2620, 0),
        "cv-adapt": (701, 137),
    }
    if (len(rows), sum(len(r["labels"]) for r in rows)) != counts[name]:
        raise ValueError("Missing expected segments or word markings")
    return rows


def wave(row):
    if "source" not in row:
        return audio(row)
    with sf.SoundFile(row["path"]) as f:
        if row["source"] == "DataHive":
            sr = f.samplerate
            x = np.empty((len(f) * RATE + sr - 1) // sr, dtype=np.float32)
            for i in range(0, len(f), 20 * sr):
                a, b = max(0, i - 2 * sr), min(len(f), i + 22 * sr)
                f.seek(a)
                y = resample_poly(
                    f.read(b - a, dtype="float32", always_2d=True).mean(axis=1), RATE, sr
                )
                off = (i - a) * RATE // sr
                pos = i * RATE // sr
                n = min(len(x) - pos, 20 * RATE)
                x[pos : pos + n] = y[off : off + n]
        elif f.samplerate == RATE and f.channels == 1:
            if "start" in row:
                f.seek(row["start"])
                x = f.read(row["samples"], dtype="float32")
            else:
                x = f.read(dtype="float32")
        else:
            raise ValueError("Unexpected signal format")
    if len(x) == 0 or abs(len(x) - row["samples"]) > 16 or not np.all(np.isfinite(x)):
        raise ValueError(f"Length or PCM changed {len(x)} {row['samples']}")
    return x
