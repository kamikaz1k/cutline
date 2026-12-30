"""Re-key the original Nemotron acoustic teacher by recording ID, before sorting.

The original 80 ms teacher first sees audio at 20 ms. Never interpolate with
the next tick. In particular, the decoder transcript is not a training target.
"""

from pathlib import Path

import numpy as np

from ..distill import fingerprint, open_archive
from ..states import Features
from .shared import C20, ROOT, cache, digest, publish, source, stamp, write


def main():
    idx, rows, lens, order = source("train")
    folder = ROOT / "train-original"
    stamp(folder, dict(index=digest(C20 / "train/index.json"), teacher=fingerprint(),
                       program=digest(Path(__file__))))
    original = Features("train", verify=False)
    get = open_archive(original)
    by_id = {r["id"]: j for j, r in enumerate(rows)}
    assert len(by_id) == len(rows) == len(original.rows)
    offsets = lens.cumsum() - lens
    scores = np.empty((lens.sum(), 3, 5), np.float16)
    hidden = np.empty((lens.sum(), 288), np.int8)
    for k, (_, lengths, start) in enumerate(original.shards):
        logits, state = get(k)
        assert logits.shape == (lengths.sum(), 3, 6) and state.shape == (lengths.sum(), 288)
        margins = logits[..., 1:].astype(np.float32) - logits[..., :1].astype(np.float32)
        at = 0
        for j, length in enumerate(lengths):
            original_row = original.rows[start + j]
            i = by_id.pop(original_row["id"])
            assert lens[i] == length and rows[i]["sha256"] == original_row["sha256"]
            dst = slice(offsets[i], offsets[i] + length)
            scores[dst], hidden[dst] = margins[at:at+length], state[at:at+length]
            at += length
        assert at == len(logits)
    assert not by_id
    count, entries = 0, []
    for i, part in enumerate(idx["parts"]):
        ids = order[count:count+part["clips"]]
        def produce():
            indices = np.concatenate([np.arange(offsets[j], offsets[j]+lens[j]) for j in ids])
            assert len(indices) * 4 == part["frames"]
            return dict(original=scores[indices], original_hint=hidden[indices], lengths=4*lens[ids])
        entries.append(cache(folder / f"original-{i:03d}.npz", produce))
        count += len(ids)
        publish(original=count, ntrain=len(rows))
    assert count == len(rows)
    write(folder / "index.json", dict(parts=entries, frames=idx["frames"], count=count))
    print(count, "training clips with", len(scores), "unaltered-timing 80 ms targets")


if __name__ == "__main__":
    main()
