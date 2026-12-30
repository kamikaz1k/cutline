"""Re-audit decoded PCM, split isolation and reference timing independently of model scores."""

import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from matchbox.data import records
from matchbox.vocabulary import RATE
from .nv_dataset import ROOT, assert_disjoint, percentiles
from .nv_select import digest, save
from .nv_teacher import reference_file


def timing_differences(pairs):
    out = {"words": len(pairs)}
    for k in ("start", "end"):
        errors = np.array([(a[k] - b[k]) * 1000 for a, b in pairs])
        out[k] = dict(
            signed_ms=percentiles(errors.tolist()),
            absolute_ms=percentiles(np.abs(errors).tolist()),
            within_80_ms=int(np.sum(np.abs(errors) <= 80.01)),
            over_200_ms=int(np.sum(np.abs(errors) > 200.01)),
        )
    return out


def old_training_hashes():
    existing = set()
    count = 0
    for source in ("kokoro", "cv-adapt", "interviews", "libri", "voice-training", "collected"):
        for r in records(ROOT.parent / source, "train"):
            pcm, sr = sf.read(r["path"], dtype="int16")
            if sr != RATE or pcm.ndim != 1:
                raise ValueError("Unexpected training data format")
            existing.add(hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest())
            count += 1
    return count, existing


def check(root, original=True):
    start = time.monotonic()
    audit = json.loads((root / "audit.json").read_text())
    ctc = {}
    for i in audit["parts"]:
        reference = json.loads(reference_file(i).read_text())
        if reference["plan"] != audit["plan_sha256"]:
            raise ValueError("Wrong timing reference")
        ctc.update(reference["ctc"])
    n_old, previous = old_training_hashes() if original else (0, set())
    report = dict(original_train_items_checked=n_old, by_split={})
    all_rows = []
    seen = set()
    for split in ("train", "dev", "test"):
        if digest(root / split / "index.jsonl") != audit["splits"][split]["manifest_sha256"]:
            raise ValueError("Changed input manifest")
        rows = list(records(root, split))
        all_rows.extend(rows)
        pairs = []
        comparison = defaultdict(list)
        levels = []
        counts = Counter()
        for i, r in enumerate(rows):
            pcm, sr = sf.read(r["path"], dtype="int16")
            code = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
            if (
                code in seen
                or code != r["sha256"]
                or len(pcm) != round(RATE * r["seconds"])
                or pcm.ndim != 1
                or sr != RATE
            ):
                raise ValueError("Unexpected audio, length, or duplicate")
            if code in previous and split != "train":
                raise ValueError("Speech overlaps existing training data")
            seen.add(code)
            values = pcm.astype(np.float32) / 32768.0
            rms = float(np.mean(values**2)) ** 0.5
            levels.append(20 * np.log10(max(1e-9, rms)))
            counts.update(
                clips=1, silent=int(rms == 0), clipping=int(np.any(np.abs(values) >= 0.99995))
            )
            if r["events"]:
                other = ctc.get(r["path"].stem)
                if not other or [e["word"] for e in other] != [e["word"] for e in r["events"]]:
                    counts.update(ctc_missing_clips=1)
                    continue
                pairs.extend(zip(r["events"], other))
                for e, b in zip(r["events"], other):
                    if b["alignment_score"] >= 0.5:
                        comparison[e["word"]].append((e, b))
            if i and i % 5000 == 0:
                print(split, i, len(rows), round(time.monotonic() - start, 1), flush=True)
        confident = [p for p in pairs if p[1]["alignment_score"] >= 0.5]
        report["by_split"][split] = dict(
            counts=counts,
            rms_dbfs=percentiles(levels),
            timing=timing_differences(pairs),
            confident=timing_differences(confident),
            by_word={w: timing_differences(t) for w, t in comparison.items()},
        )
    assert_disjoint(all_rows)
    report.update(
        checked=len(all_rows),
        unique_pcm=len(seen),
        overlap_original_training_pcm=len(previous & seen),
        known_group_overlap=0,
        document_overlap=0,
    )
    save(root / "quality.json", (json.dumps(report, indent=2) + "\n").encode())
    print(
        "Checked",
        len(all_rows),
        "unique",
        len(seen),
        "original overlap",
        len(previous & seen),
        round(time.monotonic() - start, 1),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--skip-original", action="store_true")
    args = p.parse_args()
    check(args.root, not args.skip_original)
