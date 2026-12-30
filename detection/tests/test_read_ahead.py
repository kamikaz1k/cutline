import numpy as np
import pytest

from detection.read_ahead import schedule, report
from detection.tokens import steps


def test_prebuffer_uses_seven_updates():
    costs = np.full(steps(16000), 10.0)
    result = schedule(costs, 16000)
    assert result["first_ms"] == 70
    assert result["late"] == 0
    assert result["ticks"] == 19
    assert schedule(costs, 16000, 69)["late"] == 1
    r = report([(16000, costs), (16000, costs * 2)])
    assert r["under100"] == 1
    assert r["settings"]["99"]["startup_late"] == 1
    assert r["settings"]["prefill"]["late_steps_after_start"] == 0
    with pytest.raises(ValueError):
        schedule(costs[:8], 16000)


def test_bounded_read_ahead_matches_sequential_worker():
    rng = np.random.default_rng(72)
    for samples in [200, 3200, 15990, 24000, 54769, 160000]:
        for prefill in (0, 80, 99, 155):
            finish = 0.0
            delta = []
            costs = rng.uniform(2, 140, size=steps(samples))
            for i, cost in enumerate(costs):
                tick = 20 + 80 * i
                if tick >= 500 + samples / 16:
                    break
                release = 0 if tick <= 1000 else tick - 1000 + prefill
                finish = max(finish, release) + cost
                delta.append(max(0, finish - prefill - max(0, tick - 500)))
            item = schedule(costs, samples, prefill)
            assert item["worst_shortfall_ms"] == pytest.approx(max(delta))
            assert item["ticks"] == len(delta)
            assert item["late"] == sum(v > 0 for v in delta)


def test_first_step_after_reset_is_counted_separately():
    a = np.full(steps(16000), 10.0)
    b = a.copy()
    a[0], b[10] = 300, 125
    result = report([(16000, a), (16000, b)])
    assert result["first_steps_over_period"] == 1
    assert result["later_steps_over_period"] == 1
    assert result["first_step_ms"]["50"] == 155
    assert result["first_500_ms"]["50"] == 215


def test_long_pauses_do_not_disappear_into_unbounded_prefetch():
    costs = np.zeros(steps(320000))
    costs[120] = 580
    assert schedule(costs, 320000)["late"] == 1
    assert schedule(costs, 320000)["worst_shortfall_ms"] == pytest.approx(80)
    assert schedule(costs, 320000, lead_ms=1500)["late"] == 0
