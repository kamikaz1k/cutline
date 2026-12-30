"""Assemble training-only numerical inputs on the Mac. No remote access here."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.nv_assets import PUBLIC

from ..bird_data import phones
from ..bird_features import Features
from ..bird_folds import DEST, indices
from ..bird_io import digest, read
from ..earlybird_corpus import pcm, write
from ..earlybird_stream import block_stream
from .common import OUT, PILOT, publish
from .spectrum import spectral

PACK = OUT / "train"
SCHEMA = 1
PER_PART = 4


def validate(rows):
    with (PUBLIC / "audio_license.csv").open() as file:
        tags = {r[0].strip(): r[1].strip().lower() for r in list(csv.reader(file))[1:] if r}
    if not all(r["split"] == "train" and tags.get(r["recording"]) == "cc-by" for r in rows):
        raise ValueError("Unexpected recording or split")
    fold = np.full(len(rows), -1, np.int8)
    for f in range(3):
        _, pred = indices(rows, f)
        assert (fold[pred] == -1).all()
        fold[pred] = f
    assert (fold >= 0).all()
    return fold


def arrays(main, other, shard, folds, marks):
    _, lens, start = main.items[shard]
    stop = start + len(lens)
    assert np.array_equal(lens, other.items[shard][1])
    x = np.stack((main.get(shard), other.get(shard)), axis=0)
    y = np.stack((main.true[shard], other.true[shard]), axis=0).astype(np.int8)
    phase = np.asarray([r[2] for r in other.meta[start:stop]], dtype=np.int16)
    assert np.isin(phase, [40, 60, 80]).all()
    assert x.dtype == np.int8 and x.shape == (2, int(lens.sum()), 1920)
    rows = main.rows[start:stop]
    raw = np.empty((int(lens.sum()), 1280), dtype="f")
    offset = 0
    events = []
    # Reuse the same 20 ms frames for both clocks. The shifted view can see
    # a few additional frames at the end. steps() already includes tail padding.
    for j, (row, length) in enumerate(zip(rows, lens, strict=True)):
        raw[offset : offset + length] = block_stream(pcm(row), int(length))
        for c, (a, b), first in zip(
            row["labels"], row["times"], marks.get(row["id"], []), strict=True
        ):
            events.append((j, c, a, b, first if first is not None else a))
        offset += int(length)
    base = spectral(raw)
    # Leading zeros have the same feature vector as the padding at the end.
    silence = spectral(np.zeros((1, 1280), dtype="f")).reshape(4, -1)[0]
    shifted = np.empty_like(base)
    pos = 0
    for j, n in enumerate(lens):
        a = int(phase[j]) // 20 - 1
        ori = base[pos : pos + n].reshape(int(n) * 4, -1)
        alt = shifted[pos : pos + n].reshape(int(n) * 4, -1)
        alt[:-a] = ori[a:]
        alt[-a:] = silence
        pos += int(n)
    return {
        "x": x,
        "y": y,
        "sound": np.stack((base, shifted)),
        "fold": folds[start:stop],
        "lengths": lens.astype(np.int16),
        "phase": phase,
        "events": np.asarray(events, dtype=np.int32).reshape(-1, 5),
        "kind": np.asarray(
            [("ordinary", "confusable", "target").index(row["kind"]) for row in rows], np.int8
        ),
    }


def pack(limit=None):
    PACK.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print("Verifying original training taps and split hashes", flush=True)
    main, other = Features("train"), Features("train", "shift")
    assert [(r[0], r[1]) for r in main.meta] == [(r[0], r[1]) for r in other.meta]
    assert len(main.rows) == 30768 and main.ticks == 1890124
    fold = validate(main.rows)
    marks = phones("train", main.rows)
    sig = {
        "schema": SCHEMA,
        "folds": digest(DEST),
        "main": main.source,
        "shift": other.source,
        "timing": digest(PILOT / "phones-train.json"),
        "spectrum": digest(Path(__file__).with_name("spectrum.py")),
    }
    signature = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()
    parts = []
    total = (len(main.items) + PER_PART - 1) // PER_PART
    for idx, offset in enumerate(range(0, len(main.items), PER_PART)):
        dest = PACK / f"part-{idx:03d}.npz.zst"
        meta = dest.with_suffix(".json")
        if meta.exists():
            item = read(meta)
            assert item["signature"] == signature and digest(dest) == item["sha256"]
        else:
            d = {}
            for shard in range(offset, min(offset + PER_PART, len(main.items))):
                values = arrays(main, other, shard, fold, marks)
                d.update({f"{shard - offset}_{k}": v for k, v in values.items()})
            buffer = io.BytesIO()
            np.savez(buffer, **d)
            tmp = dest.with_suffix(".pending")
            with tmp.open("wb") as output:
                subprocess.run(
                    ["zstd", "-q", "--single-thread", "-2", "-c"],
                    input=buffer.getbuffer(),
                    stdout=output,
                    check=True,
                )
            tmp.replace(dest)
            item = {
                "file": dest.name,
                "sha256": digest(dest),
                "size": dest.stat().st_size,
                "signature": signature,
                "shards": len(d) // 8,
                "clips": sum(len(v) for k, v in d.items() if k.endswith("_lengths")),
            }
            write(meta, item)
            del d, buffer
        parts.append(item)
        if idx % 5 == 0 or idx + 1 == total:
            mb = sum(p["size"] for p in parts) // 10**6
            print(
                idx + 1,
                "/",
                total,
                mb,
                "MB",
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )
            publish(parts=idx + 1, part_total=total, part_mb=mb)
        if limit and idx + 1 >= limit:
            return
    assert sum(p["clips"] for p in parts) == 30768
    manifest = {
        "source": "Du et al., NaturalVoices VC 870h, https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/tree/cf8532b9fa1875eada6af5d76bd39c882c8ed90b",
        "transform": "Training split only. Frozen Earlybird-29M features, spectral summaries and numerical training targets. Private research.",
        "license": "CC BY source tags per https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv",
        "signature": signature,
        "parts": parts,
        "ticks": main.ticks,
        "clips": len(main.rows),
        "schema": SCHEMA,
    }
    write(PACK / "index.json", manifest)
    write(OUT / "lineage-local.json", sig)
    print("Verified", digest(PACK / "index.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    pack(parser.parse_args().limit)
