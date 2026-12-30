"""Inference-only tests for causal student inputs. Never start a fit here."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from detection.cadence.task import TASK
from detection.student.model import INPUT, Head, Hints, Speech, teach
from detection.student.shared import ROOT, SPEECH


def make_data():
    gen = torch.Generator().manual_seed(1778)
    logits = torch.randn((2, 12, 15, 6), generator=gen)
    labels = torch.zeros((2, 12, 15), dtype=torch.long)
    labels[:, 9:] = -100
    kind = torch.tensor([0, 1])
    weights = torch.ones(6)
    task = torch.tensor(TASK)
    old = torch.randn((2, 3, 3, 5), generator=gen)
    rapid = torch.randn((2, 12, 15, 5), generator=gen)
    return logits, labels, kind, weights, task, old, rapid


@torch.inference_mode()
def test_original_teacher_contributes_only_on_coincident_ticks_and_age_tasks():
    args = make_data()
    logits, labels, kind, weights, task, old, rapid = args
    ref = teach("original", *args)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[:, ::4, 2:5] = False
    altered = logits.clone()
    altered[mask] *= -100
    assert ref == teach("original", altered, *args[1:])
    altered[:, 4, 3, 1] += 9
    assert ref != teach("original", altered, *args[1:])
    rapid_only = teach("rapid", *args)
    rapid[:, 9:] *= -20
    assert rapid_only == teach("rapid", *args)
    assert teach("labels", *args) == 0
    assert teach("both", *args) == teach("features", *args) == (rapid_only + ref) / 2


@torch.inference_mode()
def test_teacher_equivalence_and_padding():
    logits, labels, kind, weights, task, old, rapid = make_data()
    exact = logits[..., 1:] - logits[..., :1]
    loss = teach("rapid", logits, labels, kind, weights, task, None, exact)
    assert abs(float(loss)) < 1e-5
    assert (
        teach("both", logits, labels.fill_(-100), kind, weights, task, old, rapid) == 0
    )


@torch.inference_mode()
def test_hint_losses_cannot_change_masked_steps_or_the_exported_head():
    head = Head(width=32).eval()
    hints = Hints(width=32).eval()
    z = torch.randn(1, 12, 32)
    valid = torch.arange(12)[None] < 7
    old = torch.randn(1, 3, 288)
    rapid = torch.randn(1, 12, 128)
    loss = hints(z, valid, old, rapid)
    rapid[:, 7:] *= -5
    old[:, 2:] *= -5
    assert loss == hints(z, valid, old, rapid)
    assert not any("original" in k or "rapid" in k for k in head.arrays())


@torch.inference_mode()
def test_prefix_invariance_including_the_full_speech_network_if_present():
    rng = np.random.default_rng(1378)
    x = rng.integers(-127, 128, size=(1, 96, INPUT), dtype=np.int8)
    if SPEECH.exists() and (ROOT / "train-front/front-000.npz").exists():
        with np.load(ROOT / "train-front/front-000.npz", allow_pickle=False) as f:
            values = f["front"][:96].astype("f").reshape(1, 96, 4, 10, 32)
            scales = f["scale"][:96].astype("f")
            raw = (values * scales[..., None]).reshape(1, 96, 4, 320)
        net = Speech(SPEECH).eval()
        changed = raw.copy()
        changed[:, 57:] = 0
        features = net(torch.from_numpy(np.concatenate([raw, changed])))
        torch.testing.assert_close(features[0, :57], features[1, :57], rtol=0, atol=0)
        assert (features[0, 57:] != features[1, 57:]).any()
    else:
        other = x.copy()
        other[:, 57:] = 0
        features = torch.from_numpy(np.concatenate([x, other]))
    head = Head(width=32).eval()
    output, _ = head(features)
    torch.testing.assert_close(output[0, :57], output[1, :57], rtol=0, atol=0)
    assert (output[0, 57:] != output[1, 57:]).any()
