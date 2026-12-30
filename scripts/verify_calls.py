"""End-to-end test of uninterrupted real calls through the native live pipe.

Compare actual input/output samples after flushing. No source audio, returned
audio, call IDs or transcripts are stored. Count fully covered intervals even
if the network triggered under the wrong label, an upper bound on strict hits.
"""

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from matchbox.data import records
from matchbox.vocabulary import RATE

BASE = Path("artifacts/matchbox")


def downmix(path):
    # Bound the temporary multichannel working set with integer-second
    # boundaries and two seconds of FIR support, as in call_scores.
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        mono = np.empty((len(f) * RATE + sr - 1) // sr, dtype="<f4")
        for index in range(0, len(f), sr * 20):
            lower, upper = max(0, index - 2 * sr), min(len(f), index + 22 * sr)
            f.seek(lower)
            mix = f.read(upper - lower, dtype="float32", always_2d=True).mean(1)
            samples = resample_poly(mix, RATE, sr)
            start = (index - lower) * RATE // sr
            target = index * RATE // sr
            length = min(20 * RATE, len(mono) - target)
            mono[target : target + length] = samples[start : start + length]
    if not np.isfinite(mono).all():
        raise ValueError("Expected finite samples")
    return mono


def changed_ms(x, y):
    if len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError("Truncated or corrupt native PCM")
    delta = np.pad(x != y, (0, (-len(x)) % 16))
    return np.any(delta.reshape(-1, 16), axis=1)


def score(audio, rendered, events):
    changed = changed_ms(audio, rendered)
    regions = int(np.count_nonzero(np.diff(changed.astype(np.int8), prepend=0) > 0))
    total, overlap, full, partial = 0, 0, 0, 0
    for event in events:
        a, b = round(event["start"] * 1000), round(event["end"] * 1000)
        assert 0 <= a < b <= len(changed)
        ms = int(changed[a:b].sum())
        total += b - a
        overlap += ms
        full += int(ms == b - a)
        partial += int(0 < ms < b - a)
    return dict(
        calls=1,
        targets=len(events),
        word_ms=total,
        changed_word_ms=overlap,
        full=full,
        partial=partial,
        masks=regions,
        changed_ms=int(changed.sum()),
        false_masks=0 if events else regions,
        clean_calls=int(not events),
        clean_samples=0 if events else len(audio),
        samples=len(audio),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("apple/Assets"))
    parser.add_argument("--out", type=Path, default=BASE / "native/live-calls.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records(BASE / "calls", "test"))
    if not rows or not all(r["source"] == "DataHive" for r in rows):
        parser.error("Prepare intact timed calls first")
    totals = Counter()
    started = time.monotonic()
    command = [BASE / "censor-stream", args.assets, "beep", "500"]
    for row in rows:
        audio = downmix(row["path"])
        result = subprocess.run(
            command, input=memoryview(audio).cast("B"), stdout=subprocess.PIPE, check=True, timeout=480
        )
        rendered = np.frombuffer(result.stdout, dtype="<f4")
        totals.update(score(audio, rendered, row["events"]))
        print(
            "Calls",
            totals["calls"],
            "of",
            len(rows),
            "Word intervals changed",
            totals["full"] + totals["partial"],
            "seconds",
            round(time.monotonic() - started, 1),
            flush=True,
        )
        del audio, rendered, result
    clean_hours = totals["clean_samples"] / RATE / 3600
    metrics = dict(
        totals,
        clean_hours=clean_hours,
        hours=totals["samples"] / RATE / 3600,
        false_per_hour=totals["false_masks"] / clean_hours if clean_hours else None,
        elapsed_s=time.monotonic() - started,
        delay_ms=500,
    )
    args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
