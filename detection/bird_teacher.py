"""Align saved training-only Nemotron logits with the same immutable Earlybird prefixes."""

import numpy as np
import torch

from .branch_loss import divergence
from .distill import fingerprint, open_archive
from .states import Features as TeacherFeatures
from .states import index_batch
from .states import targets as original_targets


class Teacher:
    def __init__(self, features, device):
        if features.split != "train" or features.view != "main":
            raise ValueError("Teacher requires original training prefixes")
        self.source = fingerprint()
        original = TeacherFeatures("train", verify=False)
        get = open_archive(original)  # verifies the checkpoint, manifest and each teaching shard
        assert len(features.rows) == len(original.rows)
        locations = {r["id"]: i for i, r in enumerate(features.rows)}
        assert len(locations) == len(original.rows)
        self.rows = np.empty((features.ticks, 3, 6), np.float16)
        self.items = features.items
        for j, (_, lengths, start) in enumerate(original.shards):
            targets, _ = get(j)
            at = 0
            for k, length in enumerate(lengths):
                key = original.rows[start + k]["id"]
                i = locations.pop(key)
                assert features.meta[i] == (key, length, 20)
                dest = features.offsets[i]
                self.rows[dest : dest + length] = targets[at : at + length]
                at += length
            assert at == len(targets)
        assert not locations and np.isfinite(self.rows).all()
        # The original signals refer to (3..5), (6..8) and (9..11) steps after onset.
        for j, (_, lengths, off) in enumerate(features.items):
            ix = np.concatenate(
                [
                    original_targets(row, int(n))
                    for n, row in zip(lengths, features.rows[off : off + len(lengths)], strict=True)
                ]
            )
            assert np.array_equal(ix, features.true[j][:, 2:5])
        self.offsets = features.offsets
        self.weights = torch.tensor([0.60, 0.28, 0.12], device=device)

    def loss(self, i, pred, labels):
        _, lengths, row = self.items[i]
        ix, _ = index_batch(lengths)
        logits = torch.from_numpy(self.rows[self.offsets[row] + ix]).to(pred.device)
        return divergence(pred[:, :, 2:5], logits, labels[:, :, 2:5], self.weights)
