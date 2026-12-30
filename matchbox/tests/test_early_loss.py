"""Streaming training loss against an independent slow reference."""

import math
import random

import pytest
import torch
import torch.nn.functional as F

from matchbox.early_loss import gate_loss, windows
from matchbox.stream import first_seen_ms


def slow(logits, labels, right):
    raw = F.cross_entropy(logits, labels, reduction="none")
    pos, neg = [], []
    for scores, track in zip(raw, labels.tolist()):
        candidates = {}
        clean = []
        for t in range(len(track) - 4):
            cls = track[t]
            if any(v != cls for v in track[t : t + 5]):
                continue
            mean = scores[t : t + 5].mean()
            if cls == 0:
                if max(track[max(t - 8, 0) : t + 13]) <= 0:
                    clean.append(mean)
            elif cls > 0:
                start = t
                while start > 0 and track[start - 1] == cls:
                    start -= 1
                if not start:
                    continue
                age = (t - start) * 10 + 50
                if age <= 170 and age + first_seen_ms(right) + 40 + 10 <= 500:
                    candidates.setdefault(start, []).append(mean)
        if clean:
            neg.append(torch.stack(clean).max())
        pos.extend(torch.stack(p).min() for p in candidates.values())
    return sum(torch.stack(items).mean() for items in (pos, neg) if items)


def test_repeated_words_early_windows_and_edges():
    y = torch.zeros(1, 128, dtype=torch.long)
    y[:, :14] = 2
    y[:, 22:65] = 2
    y[:, 68:73] = 2
    y[:, 85:89] = 5
    y[:, 111:] = -100
    plan = windows(y, 24)
    assert plan.words == 2 and plan.clean == 1
    assert plan.foreground[0, 0].tolist() == list(range(22, 35))
    assert plan.foreground[0, 1].tolist() == [68] + [124] * 12
    assert not plan.background[0, 14] and plan.background[0, 99]
    assert not any(plan.background[0, 107:])
    assert windows(y, 30).foreground.shape[-1] == 7
    with pytest.raises(ValueError):
        windows(y, 24, delay=250)


@pytest.mark.parametrize("right", [12, 24, 30])
def test_vectorized_loss_and_gradients_match_reference(right):
    rng = random.Random(93)
    torch.manual_seed(109)
    y = torch.zeros(10, 128, dtype=torch.long)
    for track in y[1:]:
        for _ in range(5):
            i = rng.randint(0, 110)
            track[i : i + rng.randint(2, 22)] = rng.randint(1, 5)
    y[2, 108:] = -100
    logits = torch.randn(10, 6, 128, requires_grad=True)
    loss = gate_loss(logits, y, windows(y, right))
    expected = slow(logits, y, right)
    torch.testing.assert_close(loss, expected)
    actual_grad = torch.autograd.grad(loss, logits)[0]
    target_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, target_grad)


def test_empty_positive_and_background_batches_are_finite():
    for value in (0, -100, 4):
        y = torch.full((4, 128), value, dtype=torch.long)
        x = torch.zeros(4, 6, 128, requires_grad=True)
        score = gate_loss(x, y, windows(y, 24))
        assert math.isfinite(score.item())
        score.backward()
        assert torch.isfinite(x.grad).all()
