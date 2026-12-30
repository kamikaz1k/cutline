"""CPU only. Stub the recognizer so the checks do not require speech or weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from detection.earlybird_metrics import differences, summarize, word_result
from detection.earlybird_stream import (
    HOP,
    STEP,
    WARM,
    Alerts,
    Windows,
    block_stream,
    evidence,
)
from detection.first_sound import cut, status
from detection.mask500 import Window
from detection.tokens import steps


def update(key=0, words=(), guesses=()):
    return key, evidence(words), evidence(guesses)


def test_matching_words_and_no_substrings():
    words = evidence(
        [
            ("'Fuck!'", 0.9),
            ("Fucking", 0.95),
            ("dam", 0.5),
            ("assholes", 0.99),
            ("bitch's", 0.5),
            ("shit.", 0.8),
            ("asshole", 0.6),
            ("damn", 0.81),
        ]
    )
    assert [r[0] for r in words] == [1, 1, 2, 4, 5]
    assert [r[1] for r in words] == [0, 1, 5, 6, 7]


def test_forecast_retraction_high_water_and_cooldown():
    upcoming = update(guesses=[("shit", 0.8)])
    spoken = update(words=[("shit", 0.45)])
    tracker = Alerts()
    assert not tracker.push([upcoming], 260)
    assert tracker.push([spoken], 340) == [(2, 0.45, False)]
    assert not tracker.push([upcoming], 420)
    assert not tracker.push([spoken], 1300)
    assert tracker.push([update(words=[("shit", 0.9), ("shit", 0.9)])], 1380) == [(2, 0.9, False)]
    assert not tracker.push([update(1, [("shit", 0.99)])], 1460)
    assert Alerts(guess_threshold=0.5).push([upcoming], 260) == [(2, 0.8, True)]
    assert not Alerts(guess_threshold=0.9).push([upcoming], 260)


def test_shadow_history_does_not_alert_or_repeat():
    tracker = Alerts()
    assert not tracker.push([update(), update(1, [("damn", 0.7)])], 1620)
    assert not tracker.push([update(1, [("damn", 0.7)])], 1700)
    assert tracker.push([update(1, [("damn", 0.7), ("shit", 0.8)])], 1780) == [(2, 0.8, False)]


def test_80ms_ticks_never_access_future_samples():
    pcm = np.arange(1, 3011, dtype=np.float32)
    blocks = block_stream(pcm, 4)
    assert np.all(blocks[0, :960] == 0)
    for i, block in enumerate(blocks):
        seen = blocks[: i + 1].ravel()
        n = min(len(pcm), (20 + i * 80) * 16)
        assert np.array_equal(seen[seen > 0], pcm[:n])
    assert np.array_equal(block_stream(pcm, 3, 80)[0], pcm[:STEP])
    with pytest.raises(ValueError):
        block_stream(pcm, 1)


def test_history_is_bounded_and_promoted_once():
    calls = []

    class Model:
        def stream(self, guess):
            assert guess == 0
            calls.append([])
            dest = calls[-1]

            def feed(x):
                dest.append(int(x[0]))
                return [SimpleNamespace(words=[], guess=[])]

            return SimpleNamespace(feed=feed)

    w = Windows(Model())
    for i in range(HOP * 4):
        new = w.push(np.full(STEP, i, dtype=np.float32))
        assert new[0][0] == max(0, (i - WARM) // HOP)
        assert 1 <= len(new) <= 2
    assert calls[:3] == [list(range(k * HOP, k * HOP + HOP + WARM)) for k in range(3)]


def result(heard=340, ready=350, first=120, end=400, delay=250, clip="A"):
    w = {"word": "fuck", "label": 1, "a": 0, "b": end, "first": first}
    e = {"label": 1, "heard": heard, "ready": ready} if heard is not None else None
    return word_result(w, e, delay, 1000, "same", clip)


def test_charge_edit_reserve_block_rounding_and_missing_phones():
    assert result()["result"] == "first_only"
    assert result(ready=351)["result"] == "late"
    assert not result(first=None)["accepted"]
    assert result(delay=500, first=None)["full"]
    assert result(end=581)["result"] == "short"
    assert result(heard=None)["result"] == "no_match"
    assert not result(heard=340, ready=890, delay=100)["accepted"]
    assert result(heard=340, ready=890, delay=100)["audibleMS"] == 400


def test_self_alert_rule_agrees_with_existing_isolated_scorer():
    for t in [20, 100, 180, 260, 340, 420, 500, 580]:
        for extra in [0, 1, 9, 10, 10.001, 20, 23, 61, 89, 400]:
            for delay in (100, 250, 500):
                for first in (None, 20, 110, 180):
                    edit = cut(Window(500, 240), delay, t, extra, 16000)
                    tag = status((0, 400), first, edit)
                    r = result(t, t + extra, first, delay=delay)
                    assert r["full"] == (tag == "full")
                    assert r["accepted"] == (tag in ("full", "first_only"))


def test_paired_metrics_keep_recordings_together():
    x = [result(), result(delay=500, clip="B")]
    y = [result(ready=351), result(heard=None, clip="B")]
    assert summarize(x)["accepted"] == 2
    p = differences(x, y, draws=100)["accepted"]
    assert p["recordings"] == 1 and p["onlyEarlybird"] == 2
    assert p["paired95Points"] == [100, 100]
    with pytest.raises(AssertionError):
        differences(x, list(reversed(y)))


def test_service_costs_and_discarded_hypotheses(monkeypatch):
    from detection import earlybird_corpus as corpus
    from detection.audit_replay import check_costs

    class MockDecoder:
        def stream(self, guess):
            stream = iter([[], [("shit", 0.25)], [], [("shit", 0.99)]] + [[]] * 40)
            return SimpleNamespace(feed=lambda _: [SimpleNamespace(words=next(stream), guess=[])])

    x = np.zeros(16000, np.float32)
    n = steps(len(x))
    costs = [130, 45, 20, 18] + [12] * (n - 4)
    stamps = iter(t * 1_000_000 for i, c in enumerate(costs) for t in (200 * i, 200 * i + c))
    monkeypatch.setattr(corpus, "CLOCK", lambda: next(stamps))
    record, measured = corpus.process(x, MockDecoder())
    assert record["events"]["earlybird"] == [[2, 100]]
    assert record["times"] == {100: 95}
    assert measured == costs
    delay, peak = check_costs({"samples": len(x)}, record, np.asarray(measured))
    assert delay == {100: 95} and peak == 130
    sensitivity = Alerts(0.5)
    assert [t for t, evt in record["evidence"] if sensitivity.push(evt, t)] == [260]


def test_saved_queue_can_be_replayed_with_delayed_confidence_and_detects_drift(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from detection import earlybird_eval as grade
    from detection.earlybird_corpus import digest, write
    from detection.replay import order_hash

    src = tmp_path / "manifest.jsonl"
    src.write_text("synthetic")
    monkeypatch.setattr(grade, "MANIFEST", src)
    monkeypatch.setattr(grade, "verify", dict)
    rows = [{"id": "one", "samples": 16000, "times": [[200, 530]], "labels": [2]}]
    n = steps(rows[0]["samples"])
    timing = tmp_path / "live-00000.npy"
    np.save(timing, [120, 90, 60, 20] + [12] * (n - 4))
    inputs = tmp_path / "inputs.json"
    folder = Path(grade.__file__).parent
    write(
        inputs,
        {
            "weights": {},
            "manifest": digest(src),
            "order": order_hash(rows),
            "adapter": digest(folder / "earlybird_stream.py"),
            "runner": digest(folder / "earlybird_corpus.py"),
        },
    )
    saved = {
        "id": "one",
        "cpuNS": [12000] * n,
        "events": {"earlybird": [[2, 100]]},
        "times": {100: 130},
        "evidence": [
            [100, [update(words=[("shit", 0.23)])]],
            [180, [update(words=[("shit", 0.7)])]],
            [260, [update(words=[("shit", 0.97)])]],
        ],
    }
    write(
        timing.with_suffix(".json"),
        {
            "inputs": digest(inputs),
            "timing": digest(timing),
            "rows": [saved],
        },
    )
    variants, times, _ = grade.earlybird_outputs(tmp_path, rows)
    assert variants["confidence50"]["one"] == [[2, 180]]
    assert variants["confidence90"]["one"] == [[2, 260]]
    assert times["one"] == {100: 130, 180: 110, 260: 50}
    np.save(timing, np.zeros(n))
    with pytest.raises(ValueError, match="Bad timing shard"):
        grade.earlybird_outputs(tmp_path, rows)
