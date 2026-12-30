"""Read original conversations for local evaluation without exporting audio.

SBCSAE has utterance-level timings. Align text in its utterance, then score
a downmixed excerpt with surrounding context. Group nearby targets to avoid
duplicate matches across adjacent utterances. No training use.
"""

import json

import soundfile as sf
import torch
from scipy.signal import resample_poly

from .corpora import Aligner, BASE, PUBLIC
from .vocabulary import LABEL, RATE, words


def segment(file, a, b):
    with sf.SoundFile(file) as stream:
        stream.seek(round(a * stream.samplerate))
        data = stream.read(round((b - a) * stream.samplerate), dtype="float32", always_2d=True)
        return resample_poly(data.mean(axis=1), RATE, stream.samplerate)


def main():
    torch.set_num_threads(2)
    aligner = Aligner("cpu")
    dest = BASE / "conversation" / "test"
    dest.mkdir(parents=True, exist_ok=True)
    for file in sorted((PUBLIC / "sbc").glob("*.json")):
        wav = file.with_suffix(".wav")
        duration = sf.info(wav).duration
        d = json.loads(file.read_text())
        groups = []
        total = 0
        for a, b, t in zip(d["start"], d["end"], d["transcript"]):
            expected = sum(w in LABEL for w in words(t))
            if not expected:
                continue
            start = max(a - 0.12, 0)
            stop = min(b + 0.12, duration)
            audio = segment(wav, start, stop)
            events = aligner.align(aligner.infer([audio])[0], t)
            if events is None or len(events) != expected:
                raise ValueError(f"Cannot align {file.stem} at {a}")
            total += len(events)
            lo, hi = max(a - 1.2, 0), min(b + 1.2, duration)
            if groups and groups[-1]["stop"] >= lo:
                groups[-1]["stop"] = max(groups[-1]["stop"], hi)
            else:
                groups.append(dict(offset=lo, stop=hi, events=[]))
            for e in events:
                origin = start - groups[-1]["offset"]
                groups[-1]["events"].append(dict(e, start=e["start"] + origin, end=e["end"] + origin))
        for i, row in enumerate(groups):
            row.update(
                source="SBCSAE",
                speaker="unknown",
                split="test",
                alignment="approximate-ctc",
                kind="conversation",
                audio="../../public/sbc/" + wav.name,
                seconds=row["stop"] - row["offset"],
                case=f"{file.stem}-{i:03}",
            )
            (dest / (row["case"] + ".json")).write_text(json.dumps(row) + "\n")
        print(file.stem, total, "targets in", len(groups), "excerpts", flush=True)


if __name__ == "__main__":
    main()
