from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from detection.gate import Rule, sparse
from detection.staged import StagedRule, StagedGate, Backstop, frame_scores, join
from detection.calibrate_staged import calibrate


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("weight", [0.5, 0.7, 0.9])
def test_staged_offline_equals_bounded(lag, weight):
    rule = StagedRule(0.5, lag, weight, 1.0)
    x = np.random.default_rng(63).normal(size=(320, 3, 5)).astype("f")
    offsets = np.asarray([0, 1, 3, 6, 10, 19, 32, 199])
    sc, cls = frame_scores(x, offsets, rule)
    data = sparse(sc, cls, offsets, Rule(rule.threshold, 2, 0))
    for j, clip in enumerate(np.split(x, offsets[1:])):
        gate = StagedGate(rule)
        for frame in clip:
            gate.push(frame)
        assert gate.alerts == data.get(j, [])
        assert len(gate.early) == lag


def test_staged_does_not_backdate_second_check():
    x = np.full((7, 3, 5), -10, dtype="f")
    x[1:3, 0, 4] = 1.0
    x[4:6, 1, 4] = 8.0
    gate = StagedGate(StagedRule(5.0))
    for item in x[:5]:
        assert gate.push(item) is None
    assert gate.push(x[5]) == [5, 420]
    assert gate.push(x[6]) is None


def test_staged_dedup_is_one_way_and_class_scoped():
    rule = StagedRule(4.0)
    first = {"a": [[1, 100], [2, 340], [3, 1940], [1, 3060]]}
    second = {"a": [[1, 900], [2, 1540], [3, 1940], [1, 2020]]}
    seq = [[1, 100], [2, 340], [2, 1540], [3, 1940], [1, 2020], [1, 3060]]
    assert join(first, second, rule) == {"a": seq}
    stream = Backstop(rule)
    out = []
    for t in range(20, 3200, 80):
        out += stream.step(*[[e for e in d["a"] if e[1] == t] for d in (first, second)])
    assert out == seq
    with pytest.raises(ValueError):
        replace(rule, second=1.5)


def test_calibration_never_reads_test():
    with pytest.raises(ValueError, match="development"):
        calibrate(SimpleNamespace(rows=[{"split": "test"}]), None)
