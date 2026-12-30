"""Training-only pressure for a sustained decision before buffered audio plays.

The regular dense classification loss still trains every frame and every
word edge. This additional term rewards one early run per word and
penalizes the most misleading background run per crop. Nothing is exported.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .stream import first_seen_ms


@dataclass
class Windows:
    foreground: torch.Tensor
    background: torch.Tensor
    words: int
    clean: int
    hits: int


def windows(targets, right, hits=5, delay=500, reserve=10, pre=170):
    """Build fixed-shape indices on CPU for valid in-label decision windows."""
    # Positive labels may be inset by up to five frames. Budget conservatively
    # for the latest onset, every frame in the gate and the block release.
    inset = 50
    last = min(pre - inset, delay - reserve - first_seen_ms(right) - inset - (hits - 1) * 10) // 10
    if targets.ndim != 2 or last < 0 or not 1 <= hits <= targets.shape[1]:
        raise ValueError("No feasible training window")
    y = targets.numpy()
    b, width = y.shape
    count = width - hits + 1
    starts = np.arange(width)
    changed = np.ones_like(y, dtype=bool)
    changed[:, 1:] = y[:, 1:] != y[:, :-1]
    runs = np.maximum.accumulate(np.where(changed, starts, -1), axis=1)
    # Ignore an incomplete onset at a crop boundary. The same class can recur.
    possible = changed[:, :count] & (y[:, :count] > 0) & (runs[:, hits - 1 :] == starts[:count])
    possible[:, 0] = False
    rows, first = np.nonzero(possible)
    position = possible.cumsum(axis=1)[rows, first] - 1
    offsets = first[:, None] + np.arange(last + 1)
    valid = (offsets < count) & (
        runs[rows[:, None], np.minimum(width - 1, offsets + hits - 1)] == first[:, None]
    )
    # Disjoint positive spans each use at least 'hits' labels. An extra
    # sentinel after the last real window excludes impossible alternatives.
    indices = np.full((b, width // hits, last + 1), count, dtype=np.int64)
    indices[rows, position] = np.where(valid, offsets, count)
    # Leave 80 ms around labels alone when searching for difficult negatives.
    # A small timing disagreement is poor evidence for an actual false alarm.
    left = np.maximum(starts[:count] - 8, 0)
    end = np.minimum(starts[:count] + hits + 8, width)
    cumulative = np.pad((y > 0).cumsum(axis=1), ((0, 0), (1, 0)))
    clean = (
        (y[:, hits - 1 :] == 0)
        & (runs[:, hits - 1 :] <= starts[:count])
        & (cumulative[:, end] == cumulative[:, left])
    )
    return Windows(
        torch.from_numpy(indices),
        torch.from_numpy(clean),
        len(rows),
        int(clean.any(axis=1).sum()),
        hits,
    )


def gate_loss(scores, labels, plan):
    """Mean log loss in a contiguous window, pooled separately per event and per crop."""
    raw = F.cross_entropy(scores, labels, reduction="none")
    count = raw.shape[1] - plan.hits + 1
    smooth = sum(raw[:, i : i + count] for i in range(plan.hits)) / plan.hits
    fg = plan.foreground.to(scores.device)
    bg = plan.background.to(scores.device)
    padded = F.pad(smooth, (0, 1), value=1e4)
    selected = padded.gather(1, fg.flatten(1)).view_as(fg)
    best = selected.min(2).values.masked_fill(fg[:, :, 0] == count, 0)
    worst = smooth.masked_fill(~bg, 0).max(1).values
    return best.sum() / max(1, plan.words) + worst.sum() / max(1, plan.clean)
