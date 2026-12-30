"""Files for this experiment. Earlier runs remain immutable."""

import time
from pathlib import Path

from ..bird_io import digest, read
from ..earlybird_corpus import write

ROOT = Path("artifacts/detection/cadence20")
PREV = ROOT.parent / "nemotron-finetune"
OUT = ROOT / "results"
TRAIN_SHA = "29751e74f9c4549764e2f9bdf7524ad1e838f1889091427f4c7547e98ba0eee8"
MODEL_SHA = "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5"
PREV_TRAIN_SHA = "570a95cbdfbd037cde15de7cd01887bc263ce4f2d649b174ce512d323225bb00"
BUDGETS = (100, 250, 500)


def publish(**values):
    from matchbox.podcast_report import publish as send

    assert all(type(v) in (int, float) for v in values.values())
    send(
        {"evaluation": {"c20_" + k: v for k, v in dict(values, updated=time.time()).items()}},
        merge="evaluation",
    )


__all__ = [
    "BUDGETS",
    "MODEL_SHA",
    "OUT",
    "PREV",
    "PREV_TRAIN_SHA",
    "ROOT",
    "TRAIN_SHA",
    "digest",
    "publish",
    "read",
    "write",
]
