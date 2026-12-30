"""Disk-backed, clip-isolated cache of causal 80 ms speech representations."""

import json

import numpy as np
from .corpus import ROOT, digest, dataset
from .tokens import steps


WINDOWS = {
    "original": ((3, 5), (6, 8), (9, 11)),
    "onset": ((1, 2), (2, 3), (3, 5)),
    "prefix": ((0, 1), (1, 2), (2, 4)),
}


def targets(row, count, mode="original"):
    """Inclusive onset ages, measured in 80 ms ticks. No anticipatory labels."""
    labels = np.zeros((count, 3), np.int64)
    for (start, _), category in zip(row["times"], row["labels"], strict=True):
        if start % 80:
            raise ValueError("Unexpected timestamp grid")
        onset = start // 80
        for h, (first, last) in enumerate(WINDOWS[mode]):
            segment = labels[onset + first : onset + last + 1, h]
            # A single slot cannot teach two different labels. Discard only that slot.
            segment[:] = np.where((segment == 0) | (segment == category), category, -100)
    return labels


def index_batch(lengths):
    # Future padding may never cross into another recording.
    spans = np.arange(int(max(lengths)))[None]
    offsets = (np.cumsum(lengths) - lengths)[:, None]
    valid = spans < lengths[:, None]
    return np.where(valid, offsets + spans, 0), valid


class Features:
    def __init__(self, split, verify=True, mode="original"):
        if mode not in WINDOWS:
            raise ValueError("Unknown onset windows")
        self.src = ROOT / f"nemotron-80-{split}"
        header = json.loads((self.src / "summary.json").read_text())
        if header["manifest"] != digest(ROOT / (split + ".jsonl")) or header["layers"] != [16, 24]:
            raise ValueError("Feature order or input manifest changed")
        manifest = {r["id"]: r for r in dataset(split)}
        self.rows = []
        self.shards = []
        self.frames = []
        self.labels = []
        for meta in sorted(self.src.glob("events-*.json")):
            rec = json.loads(meta.read_text())
            states = self.src / meta.name.replace("events", "states").replace("json", "npz")
            if verify and digest(states) != rec["state_sha256"]:
                raise ValueError("Corrupt feature cache")
            rows = [manifest.pop(e["id"]) for e in rec["alerts"]]
            lengths = np.array([steps(r["samples"]) for r in rows], np.int32)
            if split == "train":
                self.labels.append(
                    np.concatenate(
                        [targets(r, int(n), mode) for r, n in zip(rows, lengths, strict=True)]
                    )
                )
            self.shards.append((states, lengths, len(self.rows)))
            self.rows.extend(rows)
            self.frames.extend(lengths.tolist())
        if manifest or sum(self.frames) != header["frames"]:
            raise ValueError("Unexpected clip count")
        self.lengths = np.array(self.frames, np.int32)
        self.offsets = np.cumsum(self.lengths) - self.lengths

    def read(self, j):
        path, lengths, _ = self.shards[j]
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(lengths, z["lengths"]):
                raise ValueError("Corrupt feature offsets")
            q = z["values"]
            scales = z["scales"]
        if q.shape != (int(sum(lengths)), 2, 1024) or scales.shape != (len(q), 2, 1):
            raise ValueError("Malformed shard")
        return q, scales

    def batches(self, shuffle=None):
        order = np.arange(len(self.shards))
        if shuffle is not None:
            shuffle.shuffle(order)
        for j in order:
            q, s = self.read(j)
            _, lengths, offset = self.shards[j]
            index, valid = index_batch(lengths)
            labels = (
                np.where(valid[:, :, None], self.labels[j][index], -100) if self.labels else None
            )
            yield q[index], s[index], labels, valid, offset

    def moments(self):
        if not self.labels:
            raise ValueError("Normalization is fitted on training recordings only")
        sx = np.zeros(2048, np.float64)
        squares = sx.copy()
        n = 0
        for j in range(len(self.shards)):
            z, s = self.read(j)
            x = (z[::13].astype(np.float32) * s[::13]).reshape(-1, 2048)
            sx += np.sum(x, axis=0, dtype=np.float64)
            squares += np.sum(x * x, axis=0, dtype=np.float64)
            n += len(x)
        mean = sx / n
        std = np.sqrt(np.maximum(1e-8, squares / n - mean**2))
        floor = np.repeat([0.20, 0.002], 1024)
        return mean.astype("f"), (1 / np.maximum(std, floor)).astype("f")
