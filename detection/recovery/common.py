"""Local paths and aggregate-only training status for the Modal experiment."""

import time
from pathlib import Path

OUT = Path("artifacts/detection/earlybird-recovery")
WEIGHTS = Path("models/detection/earlybird-recovery")
PILOT = OUT.parent / "earlybird-pilot"
PRIMARY = WEIGHTS.parent / "earlybird-pilot" / "detector.json"
BUDGETS = (100, 250, 500)


def publish(**counts):
    from matchbox.podcast_report import publish as save

    if not all(type(x) in (int, float) for x in counts.values()):
        raise ValueError("Only numerical counts can be published")
    metrics = {"recovery_" + k: v for k, v in counts.items()}
    metrics["recovery_updated"] = time.time()
    save({"evaluation": metrics}, merge="evaluation")
