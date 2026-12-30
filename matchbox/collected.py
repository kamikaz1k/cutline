"""Optional research arm: spontaneous speech annotated by Lameus.

The original collection comes from third-party video speech. Keep this
experiment and its artifacts local. No assumption of redistribution rights.
"""

import io
import json
import zipfile

import soundfile as sf
import torch
from scipy.signal import resample_poly

from .corpora import Aligner, BASE, PUBLIC, write_row
from .vocabulary import RATE, LABEL, words


def main():
    torch.set_num_threads(2)
    align = Aligner("cpu")
    meta = json.loads((PUBLIC / "records_annotation.json").read_text())
    n = 0
    with zipfile.ZipFile(PUBLIC / "collected_records.zip") as archive:
        for i, (key, text) in enumerate(sorted(meta.items())):
            if not any(w in LABEL for w in words(text)):
                continue
            x, sr = sf.read(
                io.BytesIO(archive.read("collected_records/" + key)), dtype="float32", always_2d=True
            )
            x = resample_poly(x.mean(axis=1), RATE, sr)
            logp = align.infer([x])[0]
            events = align.align(logp, text)
            if not events:
                raise ValueError(f"Failed alignment on {key}")
            for j, e in enumerate(events):
                if e["alignment_score"] < 0.1:
                    print("excluded", i, j, round(e["alignment_score"], 3))
                    continue
                # Isolate aligned target and only immediate coarticulation.
                lo = max(0, e["start"] - 0.14)
                hi = min(len(x) / RATE, e["end"] + 0.14)
                if j > 0:
                    lo = max(lo, (events[j - 1]["end"] + e["start"]) / 2)
                if j + 1 < len(events):
                    hi = min(hi, (e["end"] + events[j + 1]["start"]) / 2)
                if not lo <= e["start"] < e["end"] <= hi:
                    continue
                event = dict(e, start=e["start"] - lo, end=e["end"] - lo)
                row = dict(
                    source="Lameus/collected_records",
                    speaker=None,
                    kind="spontaneous",
                    events=[event],
                    alignment="wav2vec2-ctc",
                )
                write_row(
                    BASE / "collected" / "train",
                    f"collected-{i:02}-{j}",
                    row,
                    x[round(lo * RATE) : round(hi * RATE)],
                )
                n += 1
    print(n, "usable terms")


if __name__ == "__main__":
    main()
