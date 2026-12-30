"""Hardware-independent checks for the local detector pilot."""

from types import SimpleNamespace

import numpy as np
import pytest

from detection.bird_cache import layout
from detection.bird_features import labels
from detection.bird_policy import Development, LiveGate, cutoff, grid, suppress, values


def test_labels_begin_only_after_audio_and_phone_credit_is_optional():
    row = {"times": [[160, 560]], "labels": [2]}
    y = labels(row, 14, 20, [260])
    assert not y[:3].any()
    assert np.all(y[3:5, 0] == 2)
    assert np.all(y[5:8, 2] == 2)
    assert np.all(y[3:7, 5] == 2)
    assert y[3, 6] == 2 and y[4, 6] == 0
    assert y[5, 7] == 2 and y[6, 7] == 0
    z = labels(row, 14, 20, [None])
    assert not z[:, 6].any()
    assert np.array_equal(z[:, :6], y[:, :6])
    assert not labels({"times": [], "labels": []}, 5, 80, []).any()


def test_batch_gate_matches_realtime_for_every_frame():
    rng = np.random.default_rng(178)
    lens = np.array([80, 3, 40, 12], np.int32)
    owners = np.repeat(np.arange(len(lens)), lens)
    offsets = np.cumsum(lens) - lens
    x = rng.normal(size=(lens.sum(), 8, 5)).astype("f")
    for rule in list(grid()) + list(grid("later")):
        v, cls = values(x, offsets, rule)
        rule["threshold"] = 1.2
        result = suppress(np.flatnonzero(v >= rule["threshold"]), cls, owners, offsets)
        for i, (off, n) in enumerate(zip(offsets, lens)):
            tracker = LiveGate(rule)
            expected = [
                e for j, r in enumerate(x[off : off + n]) if (e := tracker.push(r, 20 + 80 * j))
            ]
            assert result.get(i, []) == expected
        # Future examples cannot change earlier scores.
        v2, _ = values(x[:80], np.array([0]), rule)
        assert np.array_equal(v[:80], v2)


def test_cooldown_calibrates_events_without_using_targets():
    x = np.array([3, 3, 2, 2, 9, 4, 5, 6, 2, 3, 4], np.float32)
    owners = np.array([0] * 4 + [1] * 3 + [2] * 4)
    cls = np.ones(len(x), int)
    is_clean = owners != 1
    offsets = np.array([0, 4, 7])
    threshold = cutoff(x, cls, is_clean, owners, offsets, 1)
    assert 3 < threshold <= 6
    assert cutoff(np.where(is_clean, x, 1000), cls, is_clean, owners, offsets, 1) == threshold
    chosen = suppress(np.flatnonzero(x >= threshold), cls, owners, offsets)
    assert len(chosen[2]) == 1 and not chosen.get(0)
    with pytest.raises(AssertionError):
        Development(SimpleNamespace(split="test"))


def test_groups_read_each_source_once():
    rs = [{"id": str(k), "samples": (k + 1) * 1000} for k in range(130)]
    for view in ("main", "shift"):
        groups = layout(rs, view)
        assert groups == layout(rs, view)
        assert {r[0] for g in groups for r in g["rows"]} == {r["id"] for r in rs}
        assert sum(len(g["rows"]) for g in groups) == len(rs)
        for g in groups:
            assert all(
                t <= g["length"] and ((phase == 20) == (view == "main"))
                for _, t, phase in g["rows"]
            )


def test_endpoint_cannot_use_a_late_extension_or_another_class():
    from detection.bird_end import active_trace, endpoint, merged

    raw = np.full((20, 8, 5), -12, dtype="f")
    raw[6, 5, 1] = 3
    raw[7, 5, 2] = 4
    events = [[2, 260]]
    evidence = active_trace(events, raw)[260]
    update = {"padding": 80, "threshold": -3}
    assert endpoint(260, 100, 8, evidence, update) == 580
    # The original hold ends at 500. A late result can no longer bridge that edit.
    times = np.zeros(len(raw))
    times[6] = 101
    stale = active_trace(events, raw, waits=times)[260]
    assert endpoint(260, 100, 8, stale, update) == 500
    assert endpoint(260, 250, 8, stale, update) == 580
    assert merged([(20, 40), (30, 45), (10, 20), (75, 75), (80, 85)]) == [[10, 45], [80, 85]]


def test_dense_clocks_cover_the_same_last_prefix_and_restart_history():
    from detection.bird_cadence import schedule

    data = SimpleNamespace(split="dev", rows=[{}, {}], lens=np.array([20, 40]))
    for hop in [80, 40, 20]:
        other = schedule(data, hop)
        assert np.all((other.lens - 1) * hop == (data.lens - 1) * 80)
        assert other.offsets.tolist() == [0, other.lens[0]]
        assert other.ticks == sum(other.lens)
    with pytest.raises(AssertionError):
        schedule(SimpleNamespace(split="test"), 40)


def test_secondary_preset_replay_has_the_same_alerts_as_the_live_gate():
    from detection.bird_presets import replay

    seed = np.random.default_rng(6516)
    scores = seed.normal(size=(151, 8, 5)).astype("f")
    service = seed.uniform(0, 8, size=(len(scores), 2))
    for rule in grid("joint"):
        rule["threshold"] = 1.05
        live = LiveGate(rule)
        want = [event for j, s in enumerate(scores) if (event := live.push(s, 20 + j * 80))]
        result = replay(scores, service, {"rule": rule})
        assert want == result["signals"]
        for _, t in want:
            assert result["costs"][t] == sum(service[(t - 20) // 80])
            assert all(t < k <= t + 400 for k, _, _ in result["trace"][t])


def test_alternate_training_clock_keeps_batch_membership():
    rows = [{"id": str(i), "samples": 9900 + 10 * i} for i in range(256)]
    main = layout(rows, "main")
    shifted = layout(rows, "shift")
    for a, b in zip(main, shifted, strict=True):
        assert [r[:2] for r in a["rows"]] == [r[:2] for r in b["rows"]]
        assert all(r[2] in {40, 60, 80} for r in b["rows"])


def test_control_rate_bootstrap_samples_whole_recordings():
    from detection.bird_score import false_rate_interval

    rows = [{"recording": str(i // 2), "samples": 14_400_000, "kind": "ordinary"} for i in range(4)]
    counts = {"early": [1, 2, 3, 0], "nemo": [2, 0, 1, 1]}
    result = false_rate_interval(rows, counts, "ordinary")
    assert result["recordings"] == 2 and result["hours"] == 1
    assert result["rateDifference"] == 2 and result["paired95"] == [2, 2]
    assert not false_rate_interval(rows, counts, "confusable")


def test_listening_file_mutes_only_selected_samples(tmp_path):
    import wave

    from detection.bird_listen import render

    x = np.full(3200, 12345, dtype="<i2")
    path = tmp_path / "check.wav"
    render(path, x, [(20, 80), (180, 200)])
    with wave.open(str(path)) as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    assert not np.any(samples[320:1280]) and not np.any(samples[2880:])
    assert np.all(samples[:320] == 12345) and np.all(samples[1280:2880] == 12345)
    assert np.all(x == 12345)


def test_context_ablation_does_not_read_later_audio_or_other_clips():
    from detection.bird_history import tracks

    raw = np.random.default_rng(774).normal(size=(45, 8, 5)).astype("f")
    all_tracks = tracks(raw, np.array([0, 12, 31]))
    partial = tracks(raw[12:26], np.array([0]))
    for a, b in zip(all_tracks, partial, strict=True):
        assert np.array_equal(a[12:26], b)


def test_browser_wave_matches_the_pcm_that_was_scored(tmp_path):
    from detection.bird_listen import render
    from detection.bird_player import muted_bytes

    x = np.arange(16000, dtype="<i2")
    cuts = [[0, 20], [60, 140], [780, 1000]]
    source = tmp_path / "original.wav"
    edited = tmp_path / "edited.wav"
    render(source, x, [])
    render(edited, x, cuts)
    assert muted_bytes(source.read_bytes(), cuts) == edited.read_bytes()
    for invalid in [[[-1, 80]], [[0, 80], [40, 60]], [[1000, 1020]]]:
        with pytest.raises(ValueError):
            muted_bytes(source.read_bytes(), invalid)


def test_sampled_clocks_start_over_at_every_recording():
    from types import SimpleNamespace

    from detection.bird_phase import PHASES, stability, stride

    raw = np.array([*range(9), *range(101, 106)])
    dense = SimpleNamespace(split="dev", offsets=np.array([0, 9]), lens=np.array([9, 5]), rows=[])
    for i, phase in enumerate(PHASES):
        layout, sampled = stride(dense, raw, phase)
        start = layout.offsets[1]
        assert np.array_equal(sampled[:start], raw[i:9:4])
        assert np.array_equal(sampled[start:], raw[i + 9 :: 4])
        assert sum(layout.lens) == len(sampled)
    stats = stability([[1, 0, 1], [1, 0, 0], [1, 0, 1], [1, 0, 1]])
    assert stats["histogram"] == [1, 0, 0, 1, 1]
    assert stats["all"] == stats["none"] == stats["changing"] == 1


def test_audio_throughput_charges_padding_and_resets_prefetch():
    from detection.bird_score import throughput
    from detection.tokens import steps

    rows = [{"samples": 16000}, {"samples": 32000}]
    sizes = [steps(r["samples"]) for r in rows]
    costs = np.repeat([2.0, 4.0], sizes)
    result = throughput(rows, costs)
    assert result["sourceSpeed"] == 3000 / sum(costs)
    assert result["prefetch"]["recordings"] == 2
    # 20, 100, 180, 260, 340, 420 and 500 ms. Each clip starts anew.
    assert result["prefetch"]["first_500_ms"]["50"] == 21.0


def test_listener_exposure_counts_nearby_cuts_at_most_once():
    from detection.bird_end import exposure, merged

    cuts = merged([(50, 150), (120, 190), (200, 315)])
    stats = exposure(100, 300, 180, cuts)
    assert stats["playBeyondMS"] == stats["playAudibleMS"] == 10
    assert stats["playOpen"] == stats["playAllowed"] == stats["playFull"] == 0
    assert exposure(100, 300, 180, [(160, 300)])["playAllowed"] == 1
    assert exposure(100, 300, 100, [(160, 300)])["playAllowed"] == 0
    whole = exposure(100, 300, 180, [])
    assert whole["playOpen"] == 1 and whole["playBeyondMS"] == 120


def test_delay_sweep_respects_block_rounding_and_can_never_save_a_short_ending():
    from detection.bird_score import playback_curve
    from detection.earlybird_metrics import word_result

    word = {"a": 100, "first": 191, "b": 400, "label": 1, "word": "sample"}
    good = {"label": 1, "heard": 340, "ready": 348}
    short = {"label": 1, "heard": 100, "ready": 110}
    details = {
        ms: [word_result(word, alert, ms, 900, "item", "clip") for alert in [good, short, None]]
        for ms in (100, 250, 500)
    }
    curve = playback_curve({"example": details})["example"]
    assert curve[175]["accepted"] == 0 and curve[200]["accepted"] == 1
    assert curve[250]["full"] == 0 and curve[275]["full"] == 1
    assert curve[500]["full"] == curve[500]["accepted"] == 1


def test_recovery_only_counts_rescues_of_previously_wholly_audible_words():
    from detection.bird_recovery import opening

    words = [(0, 100, 30), (200, 300, 250), (400, 500, 430), (600, 700, 620)]
    main = [[650, 700]]
    after = opening(words, [[30, 100], [270, 310], [600, 700]], main)
    assert (after["saved"], after["partly"], after["unchanged"]) == (1, 1, 1)
    assert after["playAllowed"] == 2 and after["playOpen"] == 1


def test_listener_intervals_resample_whole_recordings_and_weight_by_words():
    from detection.bird_recovery import paired_playback

    data = paired_playback([[1, 20, -100, 1], [-1, 120, 100, 3]], draws=600)
    assert data["targets"] == 4 and data["recordings"] == 2
    assert data["openPoints"]["delta"] == data["audibleMS"]["delta"] == 0
    assert data["pastFirstMS"]["delta"] == 35
    assert data["pastFirstMS"]["paired95"] == [20, 40]


def test_ensemble_excludes_outputs_not_trained_in_run_two():
    from detection.bird_blend import blend

    first = np.ones((41, 8, 5), "f")
    late = np.full_like(first, 5)
    mean = blend({1: first, 2: late}, [1, 2])
    assert (mean[:, 2:5] == 3).all()
    assert (mean[:, [0, 1, 5, 6, 7]] == 1).all()
    assert (first == 1).all()


def test_double_control_limit_holds_on_synthetic_scores():
    dev = Development.__new__(Development)
    dev.rows = [{"kind": key} for key in ["ordinary", "confusable"] * 10]
    dev.offsets = np.arange(20) * 10
    dev.owners = np.repeat(np.arange(20), 10)
    dev.clean = dev.owners % 2 == 0
    dev.phase = 20
    dev.hop = 80
    dev.hours = 1
    dev.words = {}
    raw = np.random.default_rng(119).normal(size=(200, 8, 5)).astype("f")
    raw[~dev.clean] += 0.5
    dev.grade = lambda results: {
        "ordinary": sum(len(a) for i, a in results.items() if i % 2 == 0),
        "confusable": sum(len(a) for i, a in results.items() if i % 2 == 1),
        "matched": 0,
        "missedMS": 0,
        "100": 0,
        "250": 0,
        "500": 0,
    }
    results = dev.select(raw, limits=(6,), near_limit=3)
    assert all(r["metrics"]["ordinary"] <= 6 and r["metrics"]["confusable"] <= 3 for r in results)


@pytest.mark.parametrize("hop", [20, 40, 80])
@pytest.mark.parametrize("delay", [100, 250, 500])
@pytest.mark.parametrize("adaptive", [False, True])
def test_stream_editor_matches_reference_with_real_queue_and_partial_tail(hop, delay, adaptive):
    from detection.bird_edit import Editor
    from detection.bird_end import active_trace, endpoint, reach

    rate = 16
    rule = {"threshold": 1, "padding": 160} if adaptive else 240
    expected = np.full(72_817, 1400, dtype="<i2")
    original = expected.tobytes()
    rng = np.random.default_rng(10)
    ticks = np.arange(20, 5300, hop)
    scores = rng.normal(size=(len(ticks), 8, 5)).astype("f")
    times = rng.integers(200_000, 8_500_000, size=len(ticks)).tolist()
    times[9] = 654_200_000
    times[28] = 139_300_000
    signals = {
        j: [j % 5 + 1, int(ticks[j])] for j in [0, 3, 9, 10, 15, 26, 32, 48, len(ticks) - 16]
    }
    out = []
    editor = Editor(out.append, delay, rule)
    ready = 0
    waits = []
    for j, tick in enumerate(ticks):
        t = int(tick)
        raw = original[2 * rate * max(0, t - hop) : 2 * rate * t]
        editor.push(raw, t, signals.get(j), scores[j], times[j])
        ready = max(t * 1_000_000, ready) + times[j]
        waits.append((ready - t * 1_000_000) / 1e6)
    editor.finish()
    traces = active_trace(list(signals.values()), scores, hop, waits=waits)
    for j, (_, t) in signals.items():
        a = reach(t, delay, waits[j])
        b = endpoint(t, delay, waits[j], traces[t], rule)
        expected[rate * a : rate * b] = 0
    assert b"".join(out) == expected.tobytes()
    assert editor.peak_bytes <= 2 * rate * (delay + hop)


def test_last_observation_pays_for_guard_queue_and_block_alignment():
    from detection.bird_opportunity import last_observation

    ticks = np.array([20, 100, 180, 260])
    # A transition at 115 ms can be protected by a block starting no later than 100 ms.
    assert last_observation(115, 370, 100, ticks, ticks) == 65
    assert last_observation(115, 370, 100, ticks, ticks + 0.5) == -15
    assert last_observation(115, 200, 250, ticks, ticks + 0.5) == 85
    assert last_observation(115, 370, 100, ticks, ticks + 190) == -115


def test_portable_history_never_reads_current_or_future_frames():
    torch = pytest.importorskip("torch")
    from detection.bird_torch import history

    core = torch.arange(1, 49, dtype=torch.float32).view(2, 6, 4, 1).requires_grad_()
    past = history(core, 5)
    assert tuple(past.shape) == (2, 6, 5, 1)
    assert not past[:, 0].any()
    assert past[0, 1, :, 0].tolist() == [0, 1, 2, 3, 4]
    assert past[1, 4, :, 0].tolist() == [36, 37, 38, 39, 40]
    past[1, 4].sum().backward()
    assert core.grad[1, :4].sum() == 5 and not core.grad[1, 4:].any()
    assert not core.grad[0].any()


def test_portable_taps_are_rounded_bounded_and_differentiable():
    torch = pytest.importorskip("torch")
    from detection.bird_torch import tap_input

    raw = torch.linspace(-4.0, 4.0, 6 * 320).view(1, 1, 6, 320)
    raw[0, 0, 0, 0] = -1000
    raw.requires_grad_()
    out = tap_input(raw)
    assert tuple(out.shape) == (1, 1, 1920)
    assert out.min() == -127 and out.max() <= 127 and torch.equal(out, out.round())
    out[0, 0, -1].backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.norm() > 0
    assert not raw.grad[0, 0, :5].any()


def test_proposal_frames_exclude_recent_primary_alerts_without_crossing_recordings():
    from detection.bird_candidates import eligible, lower_bound

    confidence = np.full(13, 2.0, dtype="f")
    confidence[[0, 10]] = 5
    labels = np.ones(13, dtype="i")
    labels[4] = 2
    mask = eligible(confidence, labels, [0, 11], [11, 2], {0: [(1, 20), (1, 820)]}, 5)
    assert np.flatnonzero(mask).tolist() == [4, 9, 11, 12]
    raw = np.array([1, 2, 3, 3, 4], dtype="f")
    assert raw[raw >= lower_bound(raw, 2)].tolist() == [4]
    assert raw[raw >= lower_bound(raw, 3)].tolist() == [3, 3, 4]


def test_verifier_ceiling_obeys_opening_guard_hold_and_extra_time():
    from detection.bird_candidates import prospects

    items = [(20, 500, 1, 40)]
    assert prospects(items, [], [(2, 260), (1, 180)], 250)["possible"] == 0
    assert prospects(items, [(2, 260)], [(1, 260)], 250)["n"] == 0
    result = prospects(items, [], [(1, 260)], 250)
    assert result["n"] == result["touch"] == result["possible"] == 1
    assert result["strict"] == result["plus5"] == 0
    assert prospects([(20, 500, 1, None)], [], [(1, 260)], 250)["possible"] == 0


def test_transfer_distinguishes_matched_words_from_nearby_overlapping_edits():
    from detection.bird_transfer import subgroups

    base = {"recording": "r", "clip": "a", "word": "damn", "accepted": False, "matched": False}
    pairs = [
        base | {"start": 100, "end": 300},
        base | {"start": 500, "end": 700},
        base | {"clip": "b", "start": 100, "end": 300},
    ]
    # A different word's edit ends exactly where the second word starts.
    groups = subgroups("calls", pairs, {"a": [[1, 260]]})
    assert groups == {
        "sources": 1,
        "words": {"damn": {"n": 3, "accepted": 0, "matched": 0, "open": 2}},
    }
    assert subgroups("libri", [], {}) == {"sources": 0, "words": {}}


def test_transfer_dashboard_only_shows_numeric_summary_for_complete_study(monkeypatch):
    from detection import bird_transfer as study
    from matchbox import podcast_report

    saved = []

    def capture(data, merge):
        assert merge == "evaluation" and list(data) == [merge]
        saved.append(data[merge])

    monkeypatch.setattr(podcast_report, "publish", capture)
    values = {"fp": 1.0, "scores": {250: {"accepted": 3, "playOpen": 2}}}
    rows = [
        {
            "name": name,
            "targets": 5 if name != "libri" else 0,
            "hours": 1.5,
            "early": values,
            "nemo": values,
            "path": "private",
        }
        for name in study.SETS
    ]
    with pytest.raises(AssertionError):
        study.publish_summary(rows[:-1])
    study.publish_summary(rows)
    assert len(saved) == 1
    assert all(type(v) in (int, float) for v in saved[0].values())
    assert saved[0]["pilot_other_libri_n"] == 0
    assert "pilot_other_libri_nemo_playOpen" not in saved[0]
    assert saved[0]["pilot_other_cv_adapt_early_accepted"] == 3
    assert saved[0]["pilot_other_interviews_nemo_playOpen"] == 2


def test_transfer_recordings_use_the_original_source_across_segments(monkeypatch):
    from detection import bird_transfer as study
    from detection.replay import order_hash

    rows = [
        {"path": "same.wav", "id": "a", "samples": 16000},
        {"path": "same.wav", "id": "b", "samples": 8000},
        {"path": "another.wav", "id": "c", "samples": 8000},
    ]
    expected = order_hash(rows)
    monkeypatch.setattr(study, "recordings", lambda name: [r.copy() for r in rows])
    monkeypatch.setattr(study, "read", lambda file: {"order": expected})
    marked, order = study.read_rows("interviews")
    assert order == order_hash(marked) == expected
    assert marked[0]["recording"] == marked[1]["recording"] != marked[2]["recording"]


@pytest.mark.parametrize("length", [1, 320, 321, 597, 1291])
def test_long_transfer_reassembles_causal_windows_with_no_seam(length):
    from detection.bird_transfer import overlapping

    def rolling(x):
        y = x[:, :, :1]
        return y + np.pad(y, ((0, 0), (39, 0), (0, 0)))[:, : y.shape[1]]

    z = np.zeros((length, 1280), np.float32)
    z[:, 0] = np.arange(length)
    result, error = overlapping(z, rolling)
    assert np.array_equal(result, rolling(z[None])[0])
    assert error == 0


def test_next_round_splits_preserve_recording_groups_and_exclude_test_rows():
    from detection.bird_folds import allocate

    rows = [
        {
            "id": f"c{i}",
            "speaker": "s" + str(i // 4),
            "recording": "r" + str(i // 2),
            "sha256": str(i),
            "split": "train",
            "kind": "target",
            "words": ["damn"],
            "samples": 16000,
        }
        for i in range(36)
    ]
    assignment = allocate(rows)
    assert assignment == allocate(rows[::-1])[::-1]
    assert set(assignment) == {0, 1, 2}
    for i in range(0, 36, 4):
        assert len(set(assignment[i : i + 4])) == 1
    for change in [{"split": "test"}, {"speaker": "foreign"}, {"sha256": "1"}, {"id": "c1"}]:
        with pytest.raises(ValueError):
            allocate([rows[0] | change] + rows[1:])


def test_group_average_counts_each_linked_source_once():
    from collections import Counter

    from detection.bird_groups import analyze

    records = [{"n": 7, "earlyAccepted": 7}] + [{"n": 1, "nemoAccepted": 1} for _ in range(3)]
    result = analyze([Counter(q) for q in records])
    assert result["equalGroupPct"] == {"early": 25.0, "nemo": 75.0}
    assert result["total"]["earlyAccepted"] == 7 and result["total"]["nemoAccepted"] == 3
    assert result["leaveOneGapRange"][0] == -100.0
