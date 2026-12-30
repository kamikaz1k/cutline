"""Small synthetic checks. No corpus, Modal connection or optimizer steps."""

import numpy as np
import pytest
import torch

from detection.nemotune.encoder import CONTEXT, positions, shifted, to_mlx
from detection.nemotune.task import FEATURES, TASK, Head, labels, schedule


def test_shift_and_exact_window():
    for n in (1, 4, 63):
        rel = torch.randn(2, 3, n, 2 * n - 1)
        q = shifted(rel)
        _, mask = positions(n, "cpu")
        for t in range(n):
            u = max(0, t - CONTEXT)
            assert (torch.where(~mask[t])[0].tolist()) == list(range(u, t + 1))
            torch.testing.assert_close(q[:, :, t, u : t + 1], rel[:, :, t, n - 1 - t + u : n])


def test_mlx_convolution_layout():
    a = torch.arange(18).reshape(2, 1, 9)
    assert to_mlx("layers.1.conv.depthwise_conv.weight", a).shape == (2, 9, 1)
    assert to_mlx("layers.1.conv.pointwise_conv2.weight", a[:, 0]).shape == (2, 1, 9)


def test_label_clock_collisions_and_clip_reset():
    y = labels([10, 8], [[0, 3, 80, 400, 175], [0, 4, 240, 480, 320]])
    assert y.shape == (18, len(TASK))
    assert y[0].max() == 0 and y[10:].max() == 0
    assert y[2, 6] == 3 and y[3, 6] != 3
    assert y[4, 8] == -100
    with pytest.raises(AssertionError):
        labels([12], [[0, 3, 240, 400, 230]])


def test_schedule_covers_each_clip():
    x = np.array([24] * 51 + [64] * 33 + [88] * 10 + [144] * 3 + [240])
    batches = schedule(x, max_ticks=960)
    assert [k for a, b, _ in batches for k in range(a, b)] == list(range(len(x)))
    assert all(
        (b - a) * width <= 960 and width % 8 == 0 and width >= x[b - 1] for a, b, width in batches
    )
    with pytest.raises(ValueError):
        schedule([24, 4096], max_ticks=512)


@torch.no_grad()
def test_classifier_ignores_future_and_neighbouring_clips():
    torch.manual_seed(263)
    h = Head(24).eval()
    x = torch.randn(2, 27, FEATURES)
    a = h(x)
    x[1] *= 30
    x[0, 19:] = torch.randn_like(x[0, 19:]) * 50
    torch.testing.assert_close(h(x)[0, :19], a[0, :19])
    torch.testing.assert_close(h(x[:1, :19])[0], a[0, :19], atol=1e-5, rtol=1e-5)
    assert a.shape == (2, 27, len(TASK), 6)


@torch.no_grad()
def test_stream_head_matches_training_implementation():
    from detection.nemotune.realtime import Head as Live

    torch.manual_seed(48)
    model = Head(24).eval()
    x = torch.randn(1, 75, FEATURES)
    scores = model(x)[0].numpy()
    live = Live({k: v.numpy() for k, v in model.state_dict().items()})
    out = np.stack([live.step(t) for t in x[0].numpy()])
    np.testing.assert_allclose(out, scores[..., 1:] - scores[..., :1], atol=8e-6, rtol=2e-6)
    assert sum(map(len, live.cache)) == 14
    with pytest.raises(ValueError):
        live.step(x[0].numpy())


def test_incremental_gate_matches_batch_with_resets():
    from detection.nemotune.policy import MODES, Gate, predict

    z = np.random.default_rng(6122).normal(size=(174, 15, 5)).astype("f")
    off = np.array([0, 87, 88])
    owner = (np.arange(len(z))[:, None] >= off[None]).sum(1) - 1
    for mode in set().union(*MODES.values()):
        for alpha in [0.0, 0.27]:
            cfg = {"mode": mode, "smooth": alpha, "threshold": 0.36, "penalty": 0.72}
            actual = {}
            for i, clip in enumerate(np.split(z, off[1:])):
                detector = Gate(cfg)
                for j, frame in enumerate(clip):
                    event = detector.step(frame, 20 + j * 80)
                    if event:
                        actual.setdefault(i, []).append(event)
            assert actual == predict(z, off, owner, cfg)
            with pytest.raises(AssertionError):
                detector.step(z[0], 20)


def test_timing_diagnosis_respects_safety_margin_and_first_sound():
    from detection.nemotune.audit import breakdown

    def row(tick, cost, success=0):
        return {
            "a": 80,
            "p": 100,
            "accepted": success,
            "t": tick,
            "latency": None if tick is None else tick + cost - 80,
        }

    # At a delay of 100 ms, a 180 ms tick just reaches p=100 with zero service.
    words = [row(180, 0, 1), row(180, 0.1), row(260, 0.1), row(100, 5), row(None, None)]
    assert breakdown(words, 100) == dict(
        unmatched=1, intrinsicLate=1, costLate=1, short=1, **{"pass": 1}
    )


def test_stream_consumes_each_sample_once_and_flushes_tail():
    from detection.nemotune.stream import frames

    pcm = np.arange(18951, dtype=np.int16)
    blocks = list(frames(pcm))
    assert len(blocks[0]) == 320 and all(len(b) == 1280 for b in blocks[1:])
    raw = np.concatenate(blocks)
    np.testing.assert_array_equal(raw[: len(pcm)] * 32768, pcm)
    assert 48000 <= len(raw) - len(pcm) < 49280
    assert not np.any(raw[len(pcm) :])


def test_control_clip_churn_uses_distinct_clips():
    from detection.nemotune.audit import alerts

    corpus = [{"kind": kind} for kind in ["ordinary", "ordinary", "target", "confusable"]]

    def snapshot(*ids):
        return {"clips": [{"clip": i, "alerts": 2} for i in ids]}

    changes = alerts(corpus, snapshot(0, 2, 3), snapshot(1, 3))
    assert changes["ordinary"] == {"before": 1, "after": 1, "new": 1, "lost": 1, "both": 0}
    assert changes["confusable"] == {"before": 1, "after": 1, "new": 0, "lost": 0, "both": 1}


def test_streaming_edits_match_exact_expected_output_and_stay_bounded():
    from detection.nemotune.stream import verify_editor

    pcm = np.arange(32000, dtype=np.int16)
    z = np.full((50, 15, 5), -8.0, dtype="f")
    # The 260 ms alert at 100 ms delay and 10 ms cost mutes from 200 to 500.
    # A further active signal at 420 ms extends the end to 580.
    z[5, 5, 2] = 3
    cfg = {"extension": {"threshold": 1, "padding": 160}}
    times = np.full(50, 10.0)
    result = verify_editor(pcm, 100, cfg, z, times, [[3, 260]], [[200, 580]])
    assert 100 <= result["peakBufferMS"] <= 180
    with pytest.raises(AssertionError):
        verify_editor(pcm, 100, cfg, z, times, [[3, 260]], [[200, 500]])


@pytest.mark.parametrize("delay", [100, 250, 500])
def test_finer_mutes_preserve_guard_and_only_advance_by_half_a_block(delay):
    from detection.bird_end import reach
    from detection.nemotune.precision import start_ms

    for t in range(20, 1001, 80):
        for wait in [0, 8, 10, 10.001, 12.46, 20, 57.2, 250]:
            coarse = start_ms(t, wait, delay, 20)
            fine = start_ms(t, wait, delay, 10)
            assert coarse == reach(t, delay, wait)
            assert coarse - fine in (0, 10)
            assert fine >= t + wait + 20 - delay
            assert fine % 10 == 0
    with pytest.raises(ValueError):
        start_ms(260, 15, delay, 0)


@pytest.mark.parametrize("delay", [100, 250, 500])
@pytest.mark.parametrize("extension", [240, {"threshold": 0.5, "padding": 160}])
def test_precise_editor_with_serial_backlog_and_partial_final_frame(delay, extension):
    from detection.bird_end import active_trace, endpoint, merged
    from detection.nemotune.grid_stream import render
    from detection.nemotune.precision import start_ms
    from detection.recovery.grading import pending

    rng = np.random.default_rng(914)
    pcm = rng.integers(-32768, 32767, size=143700, dtype=np.int16)
    z = rng.normal(size=(150, 15, 5)).astype("f")
    signals = [[1 + (i % 5), 20 + i * 80] for i in range(2, 110, 7)]
    costs = rng.integers(1, 27488, size=len(z)) / 1000
    costs[30:36] += 117.07
    waits = pending(costs, [len(costs)])
    trace = active_trace(signals, z, waits=waits)
    cuts = merged(
        [
            (
                start_ms(t, waits[(t - 20) // 80], delay, 10),
                endpoint(t, delay, waits[(t - 20) // 80], trace[t], extension),
            )
            for _, t in signals
        ]
    )
    info = render(pcm, delay, {"extension": extension}, z, costs, signals, cuts)
    assert info["peakBufferMS"] <= delay + 80


def test_custom_stream_reader_only_uses_new_pcm():
    from detection.nemotune.listen import Model

    class Probe:
        clock = 20

        def push(self, x):
            self.clock += 80
            return len(x), {250: None}, None

    model = Model.__new__(Model)
    model.detector = Probe()
    model.delay = 250
    block = np.zeros(1280, np.float32)
    assert model.push(block, 20) == (None, 320)
    assert model.push(block, 100) == (None, 1280)
    with pytest.raises(ValueError):
        model.push(block, 100)


@pytest.mark.parametrize("grid", [10, 20])
def test_common_timing_matches_scalar_editor(grid):
    from detection.bird_end import endpoint
    from detection.nemotune.precision import start_ms
    from detection.nemotune.timing import coverage, pulses

    words = [
        {"label": 3, "clip": 0, "t": 260, "p": 50, "b": 720},
        {"label": 1, "clip": 1, "t": 20, "p": 10, "b": 410},
        {"label": 4, "clip": 1, "t": None, "p": 55, "b": 380},
        {"label": 5, "clip": 2, "t": 340, "p": 140, "b": 490},
    ]
    z = np.zeros((24, 15, 5))
    z[5:9, 5, 2] = 2
    z[10:, 5, 0] = 2
    active = pulses(words, z, [0, 9, 12], [9, 3, 12], 1)
    assert active[0] == (False, True, True, True, True)
    assert active[1] == (True, True) and not active[2]
    rng = np.random.default_rng(420)
    durations = rng.uniform(1, 340, (100, 6))
    durations[:, 0] = rng.choice([8, 10, 12, 20, 20.1, 21, 1000], len(durations))
    passed = 0
    for waits in durations:
        for w, path in zip(words, active, strict=True):
            if w["t"] is None:
                continue
            t = w["t"]
            start = start_ms(t, waits[0], 250, grid)
            update = [(t + 80 * j, int(on), waits[j]) for j, on in enumerate(path, 1)]
            end = endpoint(t, 250, waits[0], update, {"threshold": 1, "padding": 160})
            passed += int(start <= w["p"] and end >= w["b"])
    assert coverage(words, active, durations, 250, grid, 160) == passed / len(durations)


def test_streaming_alerts_follow_input_tick_and_exclude_delayed_matches():
    from detection.nemotune.grid_stream import stats

    word = {"label": 2, "a": 10, "b": 96}
    ref = {
        "clips": [
            {"kind": "target", "a": 0, "b": 100, "events": [word]},
            {"kind": "ordinary", "a": 100, "b": 220, "events": []},
            {"kind": "confusable", "a": 260, "b": 340, "events": []},
        ],
        "samples": 16000,
    }
    scorer = {
        "associate": lambda words, records: {0: 1},
        "overlap": lambda clip, cuts: sum(
            max(0, min(clip["b"], b) - max(clip["a"], a)) for a, b in cuts
        ),
    }
    alerts = [[1, 20], [2, 100], [3, 180], [3, 260], [5, 340]]
    for grid in [20, 10]:
        result = stats(ref, scorer, 250, {"extension": 240}, alerts, None, np.ones(5), grid)
        assert result["matched"] == 1 and result["controlMS"] == 200
        assert result["unmatchedByTick"] == {"ordinary": 1, "confusable": 1, "target": 1, "gap": 1}
