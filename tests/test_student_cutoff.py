"""Control-only operating points and the unchanged E02 arms."""

import numpy as np
import pytest

from detection.student import model, predict, shared
from detection.student.cutoff import LOCK, frozen, tighten


def test_five_distillation_arms_are_agreed():
    assert predict.ARMS == model.VARIANTS == shared.VARIANTS
    assert len(predict.TAGS) == 10 and "features-6" in predict.TAGS


def apply_cut(values, limits, cutoff=1.5, groups=(0, 1)):
    data = np.asarray(values, dtype=np.float32)
    a, b = data.shape
    return tighten(
        data.ravel(),
        np.ones(data.size, dtype=np.int8),
        np.repeat(np.arange(a), b),
        b * np.arange(a),
        np.array(groups),
        cutoff,
        limits,
    )


def test_ordinary_and_similar_cannot_subsidize_one_another():
    hits = np.zeros((2, 24))
    hits[:, [0, 1, 9, 18]] = [[7, 4, 5, 8], [6, 7, 2, 4]]
    # Same class at t+80ms is inside the refractory interval.
    loose = apply_cut(hits, (3, 3))
    assert loose["threshold"] == 1.5 and loose["after"] == [3, 3]
    tighter = apply_cut(hits, (2, 1))
    assert tighter["before"] == [3, 3] and tighter["after"] == [2, 1]
    assert tighter["threshold"] == 6
    with pytest.raises(AssertionError):
        apply_cut(hits, (1, 1), groups=(0, 2))


def test_duplicate_scores_and_empty_groups_do_not_open_the_gate():
    hits = np.zeros((2, 18))
    hits[0, [0, 9]] = 2.5
    c = apply_cut(hits, (1, 3))
    assert c["threshold"] > 2.5 and c["after"] == [0, 0]
    hits[0, 9] = np.nextafter(np.float32(2.5), np.float32(np.inf))
    assert apply_cut(hits, (1, 1))["after"] == [1, 0]
    assert apply_cut(hits, (0, 0))["after"] == [0, 0]


def test_secondary_lock_if_present():
    if not LOCK.exists():
        pytest.skip("Optional control-only comparison")
    rec = frozen()
    for data in rec["settings"].values():
        assert data["strict"]["threshold"] >= data["primary"]["threshold"]
        for arm in data.values():
            assert all(
                0 <= n <= min(old, limit)
                for n, old, limit in zip(
                    arm["after"], arm["before"], arm["limits"], strict=True
                )
            )


def test_secondary_results_are_separate_from_phone_rules():
    from detection.student.report import cutoff_diagnostic

    doc = cutoff_diagnostic()
    if not doc:
        pytest.skip("Optional control-only results")
    for ms, variants in doc.items():
        baseline = variants["original"]["stats"]
        for row in variants.values():
            s = row["stats"]
            assert s["accepted"] == baseline["accepted"] + row["gained"] - row["lost"]
            assert s["ordinary"] <= baseline["ordinary"]
            assert s["confusable"] <= baseline["confusable"]
            assert not row["advances"]
        assert variants["original"]["within"] == (ms == "500")
