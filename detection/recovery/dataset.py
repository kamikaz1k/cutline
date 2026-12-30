"""Load numerical training data on one worker. Folds never share an input sequence."""

import hashlib
import io
import json
from typing import NamedTuple

import numpy as np
import torch

from .model import HEADS, targets


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Batch(NamedTuple):
    idx: torch.Tensor
    valid: torch.Tensor
    kind: torch.Tensor


class Dataset:
    def __init__(self, ticks, device):
        self.device = device
        self.ticks = ticks
        self.x = torch.empty((2, ticks, 1920), device=device, dtype=torch.int8)
        self.sound = torch.empty((2, ticks, 112), device=device, dtype=torch.int8)
        self.y = torch.empty((2, ticks, HEADS), device=device, dtype=torch.int8)
        self.scores = torch.full((2, ticks, 8, 5), float("nan"), device=device, dtype=torch.float16)
        self.shards = []
        self.pos = 0
        self.counts = np.zeros((3, 4), np.int64)

    def add(self, archive, j):
        def col(s):
            return archive[f"{j}_{s}"]

        length, fold, kind, phase, events = [
            col(s) for s in ("lengths", "fold", "kind", "phase", "events")
        ]
        assert all(len(v) == len(length) for v in [fold, kind, phase])
        assert length.min() > 0 and len(length) <= 64 and np.isin(phase, [40, 60, 80]).all()
        assert np.isin(fold, [0, 1, 2]).all() and np.isin(kind, [0, 1, 2]).all()
        assert np.all(kind[events[:, 0]] == 2)
        size = int(length.sum())
        off = self.pos
        dst = slice(off, off + size)
        for key, channels in (("x", 1920), ("sound", 112), ("y", 8)):
            arr = col(key)
            assert arr.dtype == np.int8 and arr.shape == (2, size, channels)
            if key == "y":
                assert np.isin(arr, [-100, 0, 1, 2, 3, 4, 5]).all()
                arr = np.concatenate([arr, targets(length, events, phase)], axis=-1)
            getattr(self, key)[:, dst].copy_(torch.from_numpy(arr))
        self.shards.append((off, length.astype(np.int32), fold, kind))
        for f in range(3):
            take = fold == f
            self.counts[f] += (
                take.sum(),
                length[take].sum(),
                take[events[:, 0]].sum(),
                (kind[take] == 1).sum(),
            )
        self.pos += size

    def load(self, path, expected):
        import zstandard as zstd

        assert digest(path / "index.json") == expected
        index = json.loads((path / "index.json").read_text())
        assert self.ticks == index["ticks"]
        decoder = zstd.ZstdDecompressor()
        for i, part in enumerate(index["parts"]):
            assert part["file"] == f"part-{i:03d}.npz.zst" and part["shards"] == 4
            buf = (path / part["file"]).read_bytes()
            if len(buf) != part["size"] or hashlib.sha256(buf).hexdigest() != part["sha256"]:
                raise ValueError(f"Incomplete part {i}")
            with decoder.stream_reader(io.BytesIO(buf)) as f:
                payload = f.read()
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                assert len(archive.files) == 32
                for j in range(4):
                    self.add(archive, j)
            del buf, payload
            if i % 4 == 0 or i + 1 == len(index["parts"]):
                yield {"loading": i + 1}
        assert self.pos == self.ticks and len(self.shards) == 500
        assert self.counts[:, 0].tolist() == [11593, 9576, 9599]
        assert self.counts[:, 2].tolist() == [2475, 2897, 2896]
        assert self.counts[:, 1].sum() == self.ticks

    def plan(self, holdout=None, validation=False):
        """Padding reads only the first tick of that sequence and never contributes loss."""
        if validation and holdout is None:
            raise ValueError("Expected a held-out training fold")
        result = []
        for off, lens, fold, kind in self.shards:
            keep = (
                np.ones(len(lens), bool) if holdout is None else ((fold == holdout) == validation)
            )
            if not keep.any():
                continue
            starts = (np.cumsum(lens) - lens + off)[keep, None]
            t = np.arange(int(lens[keep].max()))[None, :]
            valid = t < lens[keep, None]
            ix = starts + np.where(valid, t, 0)
            result.append(
                Batch(
                    *(torch.as_tensor(a, device=self.device) for a in (ix, valid, kind[keep, None]))
                )
            )
        return result

    def normalize(self, key, holdout=None):
        """Moments only from eligible rows, matching the original subsampling schedule."""
        take = []
        for off, lens, fold, _ in self.shards[::4]:
            idx = np.arange(0, int(lens.sum()), 13)
            if holdout is not None:
                idx = idx[np.repeat(fold, lens)[idx] != holdout]
            take.append(off + idx)
        ix = torch.as_tensor(np.concatenate(take), device=self.device)
        values = getattr(self, key)[0].index_select(0, ix).float()
        std, mean = torch.std_mean(values, dim=0, correction=0)
        return mean.cpu(), 1 / std.clamp_min(2).cpu()

    def batch(self, plan, view, primary):
        ix, ok, kind = plan

        def fetch(tensor):
            return (
                tensor[view].index_select(0, ix.reshape(-1)).reshape(*ix.shape, *tensor.shape[2:])
            )

        x = fetch(self.x)
        y = fetch(self.y)
        if primary:
            y = y[:, :, :8]
            values = (x,)
        else:
            values = (fetch(self.scores), x, fetch(self.sound))
        return values, torch.where(ok[:, :, None], y, -100).long(), kind
