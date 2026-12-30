"""Local-only paths, integrity and progress utilities for E02."""

import time
from pathlib import Path

import numpy as np

from ..bird_io import WEIGHTS, digest, read
from ..cadence.paths import ROOT as C20
from ..cadence.paths import TRAIN_SHA
from ..earlybird_corpus import write

ROOT = C20.parent / "student"
SPEECH = WEIGHTS / "speech-05.npz"
BUDGETS = (100, 250, 500)
LIMITS = {100: (156, 24, 4), 250: (602, 21, 5), 500: (741, 26, 13)}
VARIANTS = ("labels", "original", "rapid", "both", "features")


def publish(**values):
    from matchbox.podcast_report import publish as send

    assert all(type(v) in (int, float) and np.isfinite(v) for v in values.values())
    send({"evaluation": {"kd_" + k: v for k, v in dict(values, updated=time.time()).items()}},
         merge="evaluation")


def source(split):
    from ..nemotune.prepare import inputs
    from ..tokens import steps

    assert split in ("train", "dev", "test")
    if split == "train":
        assert digest(C20.parent / "train.jsonl") == TRAIN_SHA
    idx = read(C20 / split / "index.json")
    rows = inputs(split)
    assert all(row["split"] == split for row in rows) and len(rows) == idx["clips"]
    assert idx["input"]["split"] == split
    lens = np.asarray([steps(row["samples"]) for row in rows], np.int32)
    assert 4 * int(lens.sum()) == idx["frames"]
    order = np.argsort(lens, kind="stable")
    return idx, rows, lens, order


def stamp(folder, info):
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder / "source.json"
    if pin.exists():
        assert read(pin) == info, f"Inputs changed in {folder}"
    else:
        write(pin, info)


def cache(path, produce):
    marker = path.with_suffix(".json")
    if not marker.exists():
        arrays = produce()
        assert all(np.issubdtype(a.dtype, np.number) and np.isfinite(a).all()
                   for a in arrays.values())
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        write(marker, dict(file=path.name, size=path.stat().st_size, sha256=digest(path)))
    part = read(marker)
    assert part["file"] == path.name and digest(path) == part["sha256"]
    return part


__all__ = ["BUDGETS", "C20", "LIMITS", "ROOT", "SPEECH", "VARIANTS", "cache",
           "digest", "publish", "read", "source", "stamp", "write", "Path"]
