"""Ensure a timing check compares like with like and never pools the four views."""

from copy import deepcopy

import numpy as np
import pytest

from detection.cadence.bird_offsets import PHASES
from detection.cadence.bird_pairs import pass_matrix, stable
from detection.cadence.robustness import check_limits, compare


def test_ordinary_and_similar_limits_are_independent():
    old = {"ordinary": 26, "confusable": 9, "unmatched": 11, "accepted": 102}
    data = {
        "alerts": [
            dict(old),
            {**old, "ordinary": 27, "confusable": 3},
            {**old, "ordinary": 13, "confusable": 10},
            {**old, "accepted": 120, "unmatched": 12},
        ]
    }
    assert check_limits(data, old) == {
        "within_caps": [True, False, False, True],
        "within_three": [True, False, False, False],
    }
    assert compare(data, {"alerts": [old] * 4}) == [[0, 0, 0], [0, 1, -6], [0, -13, 1], [18, 0, 0]]


def test_pass_matrix_rejects_a_changed_label_or_unshifted_reference():
    x = [
        {
            "words": [
                {
                    "clip": i,
                    "index": 0,
                    "word": "A",
                    "a": p + 160,
                    "p": p + 220,
                    "b": p + 480,
                    "accepted": bool(i or p),
                }
                for i in range(2)
            ]
        }
        for p in PHASES
    ]
    assert pass_matrix(x).sum(axis=0).tolist() == [3, 4]
    for k, value in (("word", "B"), ("a", 160), ("p", 220), ("b", 480), ("clip", 0)):
        y = deepcopy(x)
        y[-1]["words"][-1][k] = value
        with pytest.raises(AssertionError):
            pass_matrix(y)


def test_stable_paired_changes_count_words_once():
    a = np.array([[1, 1, 0, 0, 1]] * 4, dtype=bool)
    b = np.array([[1, 0, 1, 1, 0]] * 4, dtype=bool)
    b[1, 4] = True
    a[1, 3] = True
    assert stable(a, b) == {
        "both": 1,
        "added": 2,
        "lost": 2,
        "neverToAlways": 1,
        "alwaysToNever": 1,
    }
