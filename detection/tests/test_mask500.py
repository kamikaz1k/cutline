from collections import deque

import numpy as np
import pytest

from detection.mask500 import Window, choose, analyze, union
from detection.render500 import render

W = Window(500, 240)


def test_no_edits_outside_editable_audio():
    assert W.interval(820, 10, 32000) == (360 * 16, 1060 * 16)
    assert W.interval(820, 20, 32000) == (360 * 16, 1060 * 16)
    assert W.interval(820, 20.001, 32000) == (380 * 16, 1060 * 16)
    assert W.interval(820, 760, 32000) is None
    assert W.interval(100, 11, 1024) == (0, 1024)
    assert W.interval(820, 9, 2000) is None
    assert union([(0, 340), (250, 700), None, (900, 1000)]) == [(0, 700), (900, 1000)]
    with pytest.raises(ValueError):
        choose([dict(split="test")], {})


def test_scoring_only_links_the_correct_class():
    rows = [
        dict(
            id="a", labels=[1, 2, 3], times=[[100, 250], [600, 1000], [1200, 1500]], samples=32000
        ),
        dict(id="b", labels=[], times=[], samples=32000, kind="ordinary"),
    ]
    alerts = {"a": [[1, 340], [2, 660], [5, 1300]], "b": [[1, 180], [2, 260]]}
    costs = {k: {t: 10 for _, t in v} for k, v in alerts.items()}
    r = analyze(W, rows, alerts, costs)
    assert (r["full"], r["partial"], r["missed"]) == (1, 1, 1)
    assert r["covered_samples"] == (150 + 300) * 16
    assert r["ordinary_alarms"] == 2
    assert r["ordinary_interruptions"] == 1
    assert r["ordinary_removed"] == 500 * 16
    assert r["outside"] == (1540 - 850) * 16


def simulate(x, ticks, ms=11, tone=False):
    times = iter([v for _ in range(200) for v in (0.0, ms / 1000)])

    class Model:
        def __init__(self):
            self.samples = 0

        def step(self, b):
            assert len(b) == (320 if self.samples == 0 else 1280)
            self.samples += len(b)
            t = self.samples // 16
            return [[1, t]] if t in ticks else []

    frames = deque([x[i : i + 320] for i in range(0, len(x), 320)])
    parts = []
    rec = render(
        lambda: frames.popleft() if frames else np.array([], np.int16),
        parts.append,
        Model(),
        W,
        tone=tone,
        timer=lambda: next(times),
    )
    return np.concatenate(parts) if parts else np.array([], np.int16), rec


@pytest.mark.parametrize("n", [0, 11, 319, 320, 321, 2560, 7999, 8000, 8001, 32000, 32983])
def test_no_trigger_preserves_every_sample(n):
    x = np.arange(n, dtype=np.int16)
    y, r = simulate(x, [])
    np.testing.assert_array_equal(y, x)
    assert r["events"] == [] and r["cuts"] == []


def test_replay_is_causal_and_charges_the_backlog():
    x = np.full(52033, 3210, np.int16)
    y, r = simulate(x, [820, 980, 2980])
    assert r["cuts"] == [(360 * 16, 1220 * 16), (2520 * 16, 3220 * 16)]
    expected = x.copy()
    for a, b in r["cuts"]:
        expected[a:b] = 0
    np.testing.assert_array_equal(y, expected)
    _, busy = simulate(x, [820], ms=110)
    assert busy["wait_ms"][820] == pytest.approx(410)
    assert busy["cuts"] == [(760 * 16, 1060 * 16)]
    beep, r = simulate(x, [820], tone=True)
    assert np.max(np.abs(beep[360 * 16 : 1060 * 16])) <= 1800
    assert np.any(beep[360 * 16 : 1060 * 16] != 0)
    np.testing.assert_array_equal(x[: 360 * 16], beep[: 360 * 16])


def test_final_partial_block_and_charged_silence():
    x = np.full(10001, -5555, np.int16)
    y, r = simulate(x, [820])
    assert r["cuts"] == [(360 * 16, len(x))]
    assert (y[360 * 16 :] == 0).all()
    assert len(x) == len(y)
    y, r = simulate(x, [1220])
    np.testing.assert_array_equal(y, x)
    assert not r["cuts"]
