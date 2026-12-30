"""Independent FP16 replay using private scratch for intermediate per-tick scores.

Only the temporary output root changes. All inference, threshold selection and
scoring functions are the locked ones used for the 4-bit run.
"""

import argparse
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import numpy as np

from ..cadence.calibrate import serial_check
from ..cadence.policy import predict as decide
from ..cadence.score import Playback
from ..recovery.evaluate import differences, intervals
from . import predict
from .calibrate import file_for, fit
from .common import CAD, ROOT, publish, read, sha, write
from .controls import COSTS
from .evaluate import grade, locked, lockfile, result_folder, seal
from .package import TAGS, depth

OUT = ROOT / "w16"
PLAN = Path("docs/DEPTH_PRECISION.md")


@contextmanager
def temporary_scores():
    """Keep the teacher inputs, packages, model and decision files at canonical paths."""
    assert predict.ROOT == ROOT
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT, prefix="scratch-") as scratch:
        # Only the local intermediate output address in predict.folder uses this root.
        predict.ROOT = Path(scratch)
        try:
            yield
        finally:
            predict.ROOT = ROOT


@contextmanager
def clip_progress(folder, total):
    """Report completed score shards without touching the locked predictor."""
    stop = Event()

    def refresh():
        previous = 0
        while not stop.wait(3):
            count = min(total, 256 * sum(1 for _ in folder.glob("scores-*.json")))
            if count > previous:
                publish(fp_clips=count)
                previous = count

    worker = Thread(target=refresh, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()


def retest(name, weights, document, baseline):
    """Keep weight depth, epoch, cutoffs, clock and inputs paired with the 4-bit runs."""
    raw = Playback("test", weights, 20)
    waits = np.load(COSTS, allow_pickle=False)
    out = result_folder(16) / "same-rules"
    rows = []
    for cfg in document["settings"]:
        if cfg["name"] != name or cfg["tier"] != "primary":
            continue
        ref = next(
            r
            for r in baseline["rows"]
            if r["tag"] == name and r["ms"] == cfg["ms"] and r["tier"] == "primary"
        )
        reference = result_folder(4) / ref["file"]
        assert sha(reference) == ref["sha256"]
        before = read(reference)
        events = decide(raw, cfg)
        serial_check(raw, cfg, events)
        after = raw.playback(
            events, cfg["ms"], cfg["extension"], waits, grid=10, details=True
        )
        change = differences(before, after)
        keys = [
            {r["clip"]: r["signals"] for r in obj["clips"]} for obj in (before, after)
        ]
        changed = sum(
            keys[0].get(i, []) != keys[1].get(i, [])
            for i in keys[0].keys() | keys[1].keys()
        )
        p = out / ref["file"]
        write(p, after)
        rows.append(
            {
                "tag": name,
                "ms": cfg["ms"],
                "selected": ref["selected"],
                "old": ref["stats"],
                "new": after["stats"],
                "change": change,
                "changedAlertClips": changed,
                "intervals": intervals(raw, before, after, "speaker"),
                "sha256": sha(p),
                "file": p.name,
            }
        )
    assert len(rows) == 3
    write(
        out / (name + ".json"),
        {
            "primary": sha(lockfile(4)),
            "precision": sha(lockfile(16)),
            "plan": sha(PLAN),
            "results": rows,
        },
    )


def run(split, name, rest, limit):
    assert name in TAGS and split in ("dev", "test")
    assert predict.ROOT == ROOT
    out = predict.folder(split, name, 16)
    marker = out / "complete.json"
    doc = locked(4)
    if split == "test":
        locked(16)
        baseline = read(result_folder(4) / "summary.json")
        assert baseline["selection"] == sha(lockfile(4))
    if marker.is_file():
        assert read(marker)["source"] == predict.signature(name, split, 16)
        if split == "dev":
            assert file_for(name, 16).exists()
        else:
            assert (result_folder(16) / "same-rules" / (name + ".json")).exists()
        return
    start = sum(
        (predict.folder(split, t, 16) / "complete.json").is_file() for t in TAGS
    )
    n = start + (8 if split == "test" else 0)
    total = read(CAD / split / "index.json")["clips"]
    publish(
        fp_steps=n,
        fp_depth=depth(name),
        fp_epoch=int(name[-2:]),
        fp_test=int(split == "test"),
        fp_active=1,
        fp_clips=0,
        fp_total=total,
    )
    with temporary_scores():
        src = predict.folder(split, name, 16)
        with clip_progress(src, total):
            predict.predict(split, name, 16, limit, rest)
        publish(fp_clips=total)
        if split == "dev":
            fit(name, 16)
        else:
            grade(16, [name])
            retest(name, predict.scores("test", name, 16), doc, baseline)
        # Retain the input, code, weights, and output hashes. Scores are regenerated
        # from the saved encoder if a subsequent analysis needs the full stream.
        for marker_name in ("source.json", "complete.json"):
            src_file = src / marker_name
            write(out / marker_name, read(src_file))
            assert sha(out / marker_name) == sha(src_file)
    publish(fp_steps=n + 1, fp_total=0)
    print("Completed diagnostic", split, name, flush=True)


def summarize():
    doc = locked(16)
    grade(16)
    rows = []
    out = result_folder(16) / "same-rules"
    for name in TAGS:
        blob = read(out / (name + ".json"))
        assert (
            blob["primary"] == sha(lockfile(4))
            and blob["precision"] == sha(lockfile(16))
            and blob["plan"] == sha(PLAN)
        )
        for row in blob["results"]:
            assert sha(out / row["file"]) == row["sha256"]
            rows.append(row)
    assert len(rows) == 24 and sum(r["selected"] for r in rows) == 12
    write(
        out / "summary.json",
        {
            "pairs": rows,
            "selection": sha(lockfile(16)),
            "source": sha(lockfile(4)),
            "plan": sha(PLAN),
            "code": sha(Path(__file__)),
        },
    )
    print("FP16 complete", doc["selected"]["preferred"], flush=True)
    publish(fp_steps=16, fp_active=0, fp_finished=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("dev", "test", "seal", "summarize"))
    p.add_argument("tag", nargs="?", choices=TAGS)
    p.add_argument("--rest", type=float, default=0.060)
    p.add_argument("--limit", type=int, default=4096)
    a = p.parse_args()
    if a.op == "seal":
        seal(16)
    elif a.op == "summarize":
        summarize()
    else:
        run(a.op, a.tag, a.rest, a.limit)
