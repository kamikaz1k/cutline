"""Shared names, numerical progress counters and receipts."""

import time
from pathlib import Path

from ..bird_io import digest, read
from ..corpus import MODEL
from ..earlybird_corpus import write

ROOT = Path("artifacts/detection/nemotron-finetune")
TRAIN = ROOT / "train"
WEIGHTS = MODEL / "model.safetensors"
BASE = ROOT.parent / "earlybird-recovery"
BUDGETS = (100, 250, 500)


def publish(**values):
    from matchbox.podcast_report import publish as send

    assert all(type(v) in (int, float) for v in values.values())
    send(
        {"evaluation": {"tune_" + k: v for k, v in dict(values, updated=time.time()).items()}},
        merge="evaluation",
    )


__all__ = ["BASE", "BUDGETS", "ROOT", "TRAIN", "WEIGHTS", "digest", "publish", "read", "write"]
