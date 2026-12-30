"""Prepare train-only partitions for a later recovery experiment. No fitting or audio copies.

The fold for a training example tells which model must predict it. That model's
training objective and normalization must both exclude the entire fold.
"""

import hashlib
from collections import Counter

import numpy as np

from matchbox.vocabulary import WORDS

from .bird_data import PILOT, ROOT, manifest, read
from .earlybird_corpus import digest, write

FOLDS = 3
DEST = PILOT / "recovery-folds.json"


def allocate(rows):
    """Keep connected groups intact. Balance individual words and negative controls."""
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only the training manifest can be partitioned")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate clip ID")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate speech")
    groups = {}
    recordings = {}
    for r in rows:
        k = r["speaker"]
        if recordings.setdefault(r["recording"], k) != k:
            raise ValueError("Split metadata divides the same recording across groups")
        vector = groups.setdefault(k, np.zeros(len(WORDS) + 4))
        vector[:4] += [
            1,
            r["samples"],
            int(r["kind"] == "ordinary"),
            int(r["kind"] == "confusable"),
        ]
        for w in r["words"]:
            vector[4 + WORDS.index(w)] += 1
    if len(groups) < FOLDS:
        raise ValueError("Not enough independent training groups")
    goal = np.maximum(np.sum(list(groups.values()), axis=0) / FOLDS, 1.0)
    unit = {k: v / goal for k, v in groups.items()}
    state = np.zeros((FOLDS, len(goal)))
    assignment = {}
    # Stable order even if a future loader shuffles the input manifest.
    keys = sorted(unit, key=lambda k: (-float(np.linalg.norm(unit[k])), k))
    for j, key in enumerate(keys):
        score = ((state + unit[key] - 1) ** 2 - (state - 1) ** 2).sum(axis=1)
        choice = j if j < FOLDS else int(np.argmin(score))
        state[choice] += unit[key]
        assignment[key] = choice
    vector = [assignment[r["speaker"]] for r in rows]
    assert set(vector) == set(range(FOLDS))
    return vector


def describe(rows, ids):
    assert len(ids) == len(rows)
    summary = []
    for f in range(FOLDS):
        held = [r for r, j in zip(rows, ids, strict=True) if j == f]
        rest = [r for r, j in zip(rows, ids, strict=True) if j != f]
        for key in ("id", "sha256", "speaker", "recording"):
            assert {r[key] for r in held}.isdisjoint(r[key] for r in rest)
        words = Counter(w for r in held for w in r["words"])
        assert set(words) == set(WORDS)
        summary.append(
            {
                "fold": f,
                "predict": len(held),
                "fit": len(rest),
                "hours": sum(r["samples"] for r in held) / 57600000,
                "recordings": len({r["recording"] for r in held}),
                "groups": len({r["speaker"] for r in held}),
                "clipsWithoutSpeakerTag": sum(not r["group_known"] for r in held),
                "words": words,
                "timed": sum(len(r["times"]) for r in held),
                "controls": Counter(r["kind"] for r in held if not r["words"]),
            }
        )
    assert sum(x["predict"] for x in summary) == len(rows)
    assert sum(x["fit"] for x in summary) == (FOLDS - 1) * len(rows)
    return summary


def build():
    rows = manifest("train")
    ids = allocate(rows)
    payload = {
        "manifest": digest(ROOT / "train.jsonl"),
        "heldOutFold": ids,
        "sha256": hashlib.sha256(bytes(ids)).hexdigest(),
        "summary": describe(rows, ids),
    }
    if DEST.exists():
        if read(DEST) != payload:
            raise ValueError("Existing split differs. Preserve the original partition.")
    else:
        write(DEST, payload)
    for line in payload["summary"]:
        print(line)
    for f in range(FOLDS):
        fit, predict = indices(rows, f)
        assert (
            len(fit) == payload["summary"][f]["fit"]
            and len(predict) == payload["summary"][f]["predict"]
        )


def indices(rows, fold):
    """Indices of fitting and excluded examples, aligned by ID even for cached feature order."""
    if fold not in range(FOLDS):
        raise ValueError("Expected a fold from 0 to 2")
    spec = read(DEST)
    reference = manifest("train")
    if spec["manifest"] != digest(ROOT / "train.jsonl"):
        raise ValueError("Training manifest changed")
    ids = spec["heldOutFold"]
    if spec["sha256"] != hashlib.sha256(bytes(ids)).hexdigest() or ids != allocate(reference):
        raise ValueError("Unexpected fold membership")
    byid = {r["id"]: (r["sha256"], j) for r, j in zip(reference, ids, strict=True)}
    order = []
    for row in rows:
        found = byid.pop(row["id"], None)
        if row["split"] != "train" or found is None or found[0] != row["sha256"]:
            raise ValueError("Unexpected clip or split")
        order.append(found[1])
    if byid:
        raise ValueError("Expected the full training list exactly once")
    return np.flatnonzero(np.array(order) != fold), np.flatnonzero(np.array(order) == fold)


if __name__ == "__main__":
    build()
