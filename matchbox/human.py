"""Create the second, explicitly in-domain, clip-disjoint Common Voice experiment.

Only the original baseline may be evaluated on all of cv/test. With human
supervision, compare the same fixed cv-adapt/test records for both models.
"""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from .data import records


def split(root):
    source = list(records(root / "cv", "test"))
    freq = Counter(r["text"] for r in source)
    counts = Counter()
    checksums = {}
    for row in source:
        path = row.pop("path")
        clip = path.stem
        # Hash audio bytes so exact duplicate audio cannot straddle splits.
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        bucket = int(digest[:8], 16) % 10
        use = "test" if bucket < 3 else "dev" if bucket == 3 else "train"
        if row["events"] and freq[row["text"]] < 5:
            use = "test"
        if use != checksums.setdefault(digest, use):
            raise ValueError("Contradictory duplicate audio")
        dest = root / "cv-adapt" / use
        dest.mkdir(exist_ok=True, parents=True)
        row.update(
            audio=os.path.relpath(path, dest),
            split=use,
            speaker=None,
            common_prompt=freq[row["text"]] >= 5,
        )
        (dest / (clip + ".json")).write_text(json.dumps(row) + "\n")
        counts[use, "positive" if row["events"] else "clean"] += 1
    print(counts)


if __name__ == "__main__":
    split(Path("artifacts/matchbox"))
