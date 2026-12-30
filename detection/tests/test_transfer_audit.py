import pytest

from detection.transfer_audit import compare


def test_localization_is_independent_of_decision_deadline():
    row = dict(
        id="a",
        labels=[1, 1, 2, 3],
        times=[[0, 240], [2000, 2240], [4000, 4240], [6000, 6240]],
    )
    rec = dict(id="a", events=dict(direct=[[1, 420], [1, 2420], [2, 4420]]))
    costs = {"a": {420: 80, 2420: 81, 4420: 5}}
    ref = [[1, 620], [1, 2020], [2, 4621]]
    assert compare([row], [rec], costs, [ref], "direct") == {
        "both": 1,
        "live_only": 1,
        "offline_only": 1,
        "neither": 1,
        "later": 1,
        "no_match": 1,
    }
    with pytest.raises(ValueError, match="order"):
        compare([row], [rec | {"id": "b"}], costs, [ref], "direct")
