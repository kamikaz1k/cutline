"""Only numeric, recording-free summaries leave the evaluation process."""

from matchbox.podcast_report import publish
import time


def report(**stats):
    if not all(type(v) in (int, float) for v in stats.values()):
        raise ValueError("Expected aggregate numeric counts")
    # Publishing a summary from another process must not restart the clock
    # for the current recording or batch.
    if "phase" in stats or "done" in stats:
        stats["updated"] = time.time()
    publish({"evaluation": {"detection_" + k: v for k, v in stats.items()}}, merge="evaluation")
