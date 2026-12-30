"""Look for clean phrases that a first-pass detector nearly censors.

Only Atlanta training interviews are read. Exclude transcript intervals
with a target or related spelling, even if forced alignment failed. These
are noisy training labels and never ground truth for reporting accuracy.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import minimum_filter1d
from scipy.signal import find_peaks

from .corpora import BASE, write_row
from .data import example
from .evaluate import dense_probs
from .interviews import STORE, atl_transcripts, fetch_samples
from .model import restore
from .vocabulary import RATE


def blocked_intervals(rows):
    # Screen entire turns, including compounds and common uncertain regions.
    risk = re.compile(
        r"fuck|f\W*ck|shit|sh\W*t|ass\W*hole|bitch|damn|unintelligible|inaudible|unclear|xxx", re.I
    )
    return [(float(r["StTime"]), float(r["EnTime"])) for r in rows if risk.search(r["Content"])]


def candidates(probs, blocked, seed, limit=140):
    # At least six confident frames of the same class. Suppress neighbors
    # before sorting, then keep a mix of speakers by capping each recording.
    sustained = minimum_filter1d(probs[:, 1:], 6, axis=0, mode="constant")
    strongest = sustained.max(1)
    peaks, _ = find_peaks(strongest, height=0.30, distance=340)
    rng = np.random.default_rng(seed)
    found = []
    for i in sorted(peaks.tolist(), key=lambda j: -strongest[j]):
        start = round(i / 100 - rng.uniform(0.8, 1.6), 3)
        end = start + 2.4
        if start < 0 or end > (len(probs) - 1) / 100:
            continue
        if any(a < end + 0.45 and b > start - 0.45 for a, b in blocked):
            continue
        found.append((start, end, float(strongest[i])))
        if len(found) >= limit:
            break
    return sorted(found)


@torch.inference_mode()
def infer(wav, model, front, right):
    # Keep full context across chunk boundaries. Single-view scoring keeps
    # the candidate proposal pass cheap, without changing either test set.
    chunks = []
    for i in range(0, len(wav), 30 * RATE):
        lo = max(0, i - 2 * RATE)
        hi = min(len(wav), i + 32 * RATE)
        wav.seek(lo)
        x = wav.read(hi - lo, dtype="float32")
        feat, _ = example(dict(events=[]), front, right, x)
        offset = (i - lo) // 160
        chunks.append(dense_probs(feat, model)[offset : offset + 3000].copy())
    return np.concatenate(chunks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/matchbox/phonetic.pt"))
    p.add_argument("--out", type=Path, default=BASE / "mined")
    args = p.parse_args()
    output = args.out / "train"
    if output.exists():
        p.error("Choose an unused mining directory")
    torch.set_num_threads(2)
    model, front, right = restore(args.model)
    start = time.monotonic()
    per_file = {}
    for index, (key, rows) in enumerate(sorted(atl_transcripts())):
        if not re.fullmatch(r"ATL_se[0-9]_ag[0-9]_[mf]_\d{2}_\d", key):
            raise ValueError("Only training recordings are permitted")
        blocked = blocked_intervals(rows)
        with sf.SoundFile(STORE / (key + ".flac")) as wav:
            if wav.samplerate != RATE or wav.channels != 1:
                raise ValueError("Wrong source encoding")
            probs = infer(wav, model, front, right)
            selected = candidates(probs, blocked, index + 2718)
            for j, (a, b, confidence) in enumerate(selected):
                row = dict(
                    source="CORAAL/ATL",
                    speaker=key.rsplit("_", 1)[0],
                    recording=key,
                    kind="mined",
                    events=[],
                    offset=a,
                    proposal=confidence,
                )
                write_row(output, f"mined-{key}-{j:04}", row, fetch_samples(wav, a, b))
            per_file[key] = len(selected)
            print(key, len(selected), round(time.monotonic() - start, 2), flush=True)
    report = dict(
        total=sum(per_file.values()),
        source_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        recordings=per_file,
    )
    (args.out / "counts.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Total", report["total"], flush=True)


if __name__ == "__main__":
    main()
