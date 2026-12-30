import numpy as np
import pytest

from detection.audit_replay import check_costs, compare_cached, diagnostics
from detection.offline_field import WIDTH, PAD, ranges, keep, metrics
from detection.tokens import steps


def test_independent_clock_with_backlog_and_reset():
    r = {"samples": 16000}
    rec = {
        "events": {"a": [[1, 100], [2, 180]], "b": [[1, 180], [4, 260]]},
        "times": {"100": 39.0, "180": 96.0, "260": 19.0},
    }
    c = np.full(steps(16000), 3.0, dtype=np.float32)
    c[:3] = [114.0, 5.0, 96.0]
    t, peak = check_costs(r, rec, c)
    assert peak == 114 and t[100] == 39
    rec["times"]["260"] = 3
    with pytest.raises(ValueError, match="disagrees"):
        check_costs(r, rec, c)
    rec["times"].pop("260")
    with pytest.raises(ValueError, match="Missing"):
        check_costs(r, rec, c)


def test_offline_uses_only_middle_region_once():
    assert list(ranges(WIDTH + 1)) == [
        (0, WIDTH + 1, 0, WIDTH),
        (WIDTH - PAD, WIDTH + 1, WIDTH, WIDTH + 1),
    ]
    first, second = list(ranges(WIDTH * 2))
    m = {"start": 19.9, "end": 20.1, "word": "damn"}
    assert keep([m], first) == []
    assert keep([dict(m, start=1.9, end=2.1)], second) == [[5, 20000]]
    r = {
        "samples": 16000,
        "labels": [5, 5],
        "words": ["damn"] * 2,
        "times": [[500, 700], [800, 1000]],
    }
    clean = dict(r, labels=[], times=[], words=[], samples=57600000)
    s = metrics([r, clean], [[[5, 950], [5, 1700]], [[1, 100], [1, 1000]]])
    assert s["matched"] == 1 and s["relaxed"] == 2 and s["false_rate"] == 2


def test_late_completion_excluded_from_500_ms():
    row = {
        "samples": 16000,
        "id": "a",
        "speaker": "n",
        "labels": [2],
        "times": [[560, 900]],
        "words": ["shit"],
    }
    alerts = {"a": [[2, 1060], [1, 1300]]}
    result = diagnostics([row], alerts, {"a": {1060: 0.5, 1300: 3}})
    assert result["by500"] == 0 and result["by750"] == 1 and result["after_input"] == 1
    assert result["unmatched"] == 1
    assert result["words"]["shit"]["matched"] == 1
    assert compare_cached([row], alerts, {"a": [[2, 980], [1, 1300]]}) == dict(
        clips=1, identical=0, same_classes=1
    )
