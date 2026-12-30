"""Local data access and aggregate reporting for the Earlybird detector pilot."""

import json
import time
from collections import Counter
from importlib.metadata import version

from matchbox.podcast_report import publish, write

from . import bird_io
from .earlybird_corpus import ROOT, digest, pcm

read = bird_io.read
WEIGHTS = bird_io.WEIGHTS
PILOT = ROOT / "earlybird-pilot"
BUDGETS = (100, 250, 500)


def progress(stage, done, total, started, initial=0, **metrics):
    elapsed = time.monotonic() - started
    eta = max(0, total - done) * elapsed / (done - initial) if done > initial else 0
    values = dict(
        stage=stage, done=done, total=total, elapsed=elapsed, eta=eta, stamp=time.time(), **metrics
    )
    assert all(type(v) in (float, int) for v in values.values())
    publish({"evaluation": {"pilot_" + k: v for k, v in values.items()}}, merge="evaluation")


def manifest(split):
    path = ROOT / (split + ".jsonl")
    info = read(ROOT / "sample.json")[split]
    if digest(path) != info["sha256"]:
        raise ValueError("Label manifest changed")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == info["clips"] and sum(len(r["times"]) for r in rows) == info["timed_words"]
    assert all(r["split"] == split for r in rows)
    return rows


def align(split):
    from pocketsphinx import Decoder

    from .phone_alignment import SETTINGS, isolate

    assert split in ("train", "dev") and version("pocketsphinx") == "5.1.1"
    rows = [r for r in manifest(split) if r["times"]]
    path = PILOT / f"phones-{split}.json"
    source = digest(ROOT / f"{split}.jsonl")
    if path.exists():
        assert read(path)["manifest"] == source
        print("Already aligned", split, flush=True)
        return
    decoder = Decoder(**SETTINGS)
    marks, counts = {}, Counter()
    t = time.monotonic()
    for i, r in enumerate(rows, 1):
        raw = (pcm(r) * 32768).astype("<i2")
        marks[r["id"]] = []
        for word, (a, b) in zip(r["words"], r["times"], strict=True):
            transition, reason = isolate(decoder, raw, word, a, b)
            counts[reason] += 1
            marks[r["id"]].append(transition)
        if i % 100 == 0 or i == len(rows):
            progress(1 if split == "dev" else 2, i, len(rows), t, usable=counts["usable"])
            print(split, i, len(rows), counts["usable"], round(time.monotonic() - t, 1), flush=True)
    assert counts["usable"] > sum(counts.values()) * 0.8
    write(
        path,
        {
            "manifest": source,
            "settings": SETTINGS,
            "version": version("pocketsphinx"),
            "counts": counts,
            "marks": marks,
        },
    )


def phones(split, rows):
    if split == "test":
        from .phone_alignment import anchors

        return {k: [t for t, _ in v] for k, v in anchors(rows).items()}
    obj = read(PILOT / f"phones-{split}.json")
    assert obj["manifest"] == digest(ROOT / f"{split}.jsonl")
    for r in rows:
        for (a, b), t in zip(r["times"], obj["marks"].get(r["id"], []), strict=True):
            assert t is None or a < t < b
    return obj["marks"]


if __name__ == "__main__":
    for split in ["dev", "train"]:
        align(split)
        print(split, read(PILOT / f"phones-{split}.json")["counts"], flush=True)
