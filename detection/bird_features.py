"""Training examples from prefix-only taps. Never load evaluation examples for training."""

import numpy as np

from .bird_cache import directory, layout, read_source
from .bird_data import manifest, phones, read
from .bird_spec import NHEADS, WIDTH
from .earlybird_corpus import digest

# The three later windows line up with the previous teacher.
BANDS = ((80, 225), (160, 305), (240, 465), (480, 705), (720, 965))


def labels(row, n, phase, marks):
    """The active, 100 and 250 ms auxiliary targets are available only as supervision."""
    ticks = np.arange(n) * 80 + phase
    out = np.zeros((n, NHEADS), np.int32)
    for (a, b), c, t in zip(row["times"], row["labels"], marks, strict=True):
        bound = a if t is None else t
        slots = [(a + lo, a + hi) for lo, hi in BANDS]
        slots.append((a + 80, b + 10))
        for delay in (100, 250):
            # Last tick whose mute can reach the estimated second phone.
            last = bound // 20 * 20 + delay - 28
            slots.append((max(a + 60, last - (128 if delay == 250 else 96)), last))
        for h, (left, right) in enumerate(slots):
            mask = (ticks >= left) & (ticks <= right)
            current = out[mask, h]
            out[mask, h] = np.where((current == 0) | (current == c), c, -100)
    return out


class Features:
    def __init__(self, split, view="main", verify=True, partial=0):
        assert split in ("train", "dev", "test") and (view == "main" or split == "train")
        rows = manifest(split)
        self.split = split
        self.view = view
        folder = directory(split, view)
        source = read_source(split, view)
        self.source = source
        assert read(folder / "inputs.json") == source
        if not partial:
            summary = read(folder / "complete.json")
            assert summary["inputs"] == source
        links = phones(split, rows) if split == "train" else None
        self.items = []
        self.rows = []
        self.meta = []
        self.lens = []
        self.true = []
        lookup = {r["id"]: r for r in rows}
        for i, entry in enumerate(layout(rows, view)):
            if partial and i >= partial:
                break
            file = folder / f"taps-{i:04d}.npy"
            info = read(file.with_suffix(".json"))
            assert all(info[k] == v for k, v in entry.items())
            if verify:
                assert digest(file) == info["sha256"]
            nums = np.asarray([n for _, n, _ in entry["rows"]], dtype=np.int32)
            self.items.append((file, nums, len(self.rows)))
            batch = []
            for key, length, phase in entry["rows"]:
                r = lookup.pop(key)
                self.rows.append(r)
                self.lens.append(length)
                self.meta.append((key, length, phase))
                if links is not None:
                    batch.append(labels(r, length, phase, links.get(key, [])))
            if batch:
                self.true.append(np.concatenate(batch))
        self.lens = np.asarray(self.lens, dtype=np.int32)
        self.offsets = np.cumsum(self.lens) - self.lens
        self.ticks = int(self.lens.sum())
        if not partial:
            assert (
                not lookup
                and len(self.items) == summary["shards"]
                and self.ticks == summary["ticks"]
            )

    def get(self, i):
        path, lengths, _ = self.items[i]
        x = np.load(path, allow_pickle=False)
        assert x.shape == (sum(lengths), WIDTH) and x.dtype == np.int8
        return x

    def statistics(self):
        assert self.split == "train"
        s = np.zeros(WIDTH, np.float64)
        ss = s.copy()
        total = 0
        for i, (path, _, _) in enumerate(self.items):
            if i % 4:
                continue
            y = np.load(path, allow_pickle=False, mmap_mode="r")[::13].astype("f")
            total += len(y)
            s += y.sum(axis=0, dtype=np.float64)
            ss += (y * y).sum(axis=0, dtype=np.float64)
        m = s / total
        std = np.sqrt(np.maximum(ss / total - m * m, 0))
        return m.astype("f"), (1 / np.maximum(std, 2)).astype("f")

    def batch(self, i):
        x = self.get(i)
        _, lengths, off = self.items[i]
        # Bounded, right-padded sequences. No context crosses a clip.
        col = np.arange(int(max(lengths)), dtype=np.int32)[None, :]
        data = (np.cumsum(lengths) - lengths)[:, None] + col
        valid = col < lengths[:, None]
        ix = np.where(valid, data, 0)
        y = np.where(valid[:, :, None], self.true[i][ix], -100) if self.true else None
        return x[ix], y, valid, self.offsets[off]
