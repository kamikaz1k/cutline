from detection.deadline_audit import breakdown
from detection.mask500 import Window


def test_late_and_missed_alerts_are_distinct_from_window_problems():
    # onset, end, last input, service time
    cases = [
        (0, 200, 100, 10),
        (800, 1800, 1060, 10),
        (2000, 2400, 2500, 1),
        (4480, 4900, 5060, 10),
        (0, 600, 420, 90),
        (0, 960, 580, 10),
        (0, 160, 900, 10),
        (0, 160, None, 0),
    ]
    rows, alerts, times = [], {}, {}
    for i, (start, stop, tick, cost) in enumerate(cases):
        rows.append(dict(id=i, times=[[start, stop]], labels=[2], samples=100000))
        alerts[i] = [[2, tick]] if tick else []
        times[i] = {tick: cost} if tick else {}
    result = breakdown(rows, alerts, times, Window(500, 240))
    assert result["deadlines"] == {
        "on_time": 2,
        "no_compute_time": 1,
        "compute_or_queue": 1,
        "input_late": 3,
        "unmatched": 1,
    }
    assert result["coverage"] == {
        "full": 1,
        "early_stop": 1,
        "late_start": 3,
        "both": 1,
        "no_overlap": 1,
        "unmatched": 1,
    }
    assert result["input_ms"][580] == 2
    assert result["prior_audio_ms"][4480]["targets"] == 1
    assert result["prior_audio_ms"][0] == {"targets": 5, "on_time": 1}
