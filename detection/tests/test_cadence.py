"""No training or remote access. Check the 20 ms clock using small artificial sequences."""

import numpy as np
import pytest
import torch

from detection.cadence.front import dequantize, quantize
from detection.cadence.task import DetectorHead, encode, targets


def test_numeric_packing_does_not_mix_frames():
    z = np.random.default_rng(9007).normal(0, 40, (3, 52, 1024)).astype("f")
    q, s = quantize(z)
    assert q.dtype == np.int8 and s.dtype == np.float16
    v = dequantize(q, s)
    assert v.shape == z.shape and np.linalg.norm(z - v) / np.linalg.norm(z) < 0.01
    z[:, 11:] = 500
    a, b = quantize(z)
    np.testing.assert_array_equal(q[:, :11], a[:, :11])
    np.testing.assert_array_equal(s[:, :11], b[:, :11])


def test_labels_every_twenty_and_clip_isolation():
    y = targets([60, 9], [[0, 1, 100, 430, 210], [0, 4, 140, 400, 230]])
    assert y.shape == (69, 15) and not y[60:].any()
    assert y[5, 13] == 0 and y[6, 13] == 1
    assert y[9, 6] == -100 and y[13, 6] == 4 and y[14, 6] == 0
    with pytest.raises(AssertionError):
        targets([60], [[0, 1, 90, 190, 190]])


@torch.no_grad()
def test_8_16_partition_and_receptive_fields():
    from types import SimpleNamespace

    class Previous:
        def __call__(self, x, pos, mask):
            assert pos.shape[0] == x.shape[1] * 2 - 1 and mask.shape == (x.shape[1],) * 2
            return x + torch.nn.functional.pad(x[:, :-1], (0, 0, 1, 0))

    class Skip:
        def __call__(self, x, pos, mask):
            return x

    model = SimpleNamespace(layers=[Previous()] + [Skip() for _ in range(23)])
    x = torch.arange(2 * 12 * 1024, dtype=torch.float32).view(2, 12, 1024)
    fast, slow = encode(model, x)
    y = x.clone()
    y[:, 4:] += x[:, :-4]
    torch.testing.assert_close(fast, y)
    for p in slow.chunk(4, dim=-1):
        torch.testing.assert_close(p, y[:, ::4])
    assert slow.shape == (2, 3, 4096)


@torch.no_grad()
def test_dense_output_stream_prefix_and_fresh_signal():
    torch.manual_seed(4)
    model = DetectorHead(24).eval()
    f = torch.randn(2, 48, 1024)
    s = torch.randn(2, 12, 4096)
    expected = model(f, s)
    assert expected.shape == (2, 48, 15, 6)
    for k in (1, 2, 3, 4, 19, 37, 40):
        x = f.clone()
        y = s.clone()
        x[0, k:] *= -1
        y[0, (k + 3) // 4 :] *= -1
        x[1] *= 200
        y[1] *= 200
        result = model(x, y)
        torch.testing.assert_close(result[0, :k], expected[0, :k], rtol=0.0, atol=0.0)
        assert float((result[0, k] - expected[0, k]).abs().max()) > 0.0001


def test_dense_indices_preserve_clip_resets():
    from detection.cadence.fit import Data

    data = Data.__new__(Data)
    data.quad = torch.arange(4)
    ptr = torch.tensor([[0, 1, 2], [3, 4, 3]])
    assert data.expand(ptr).tolist() == [list(range(12)), list(range(12, 20)) + list(range(12, 16))]


@torch.no_grad()
def test_classifier_cache_matches_training_model():
    from detection.cadence.online import LiveHead

    torch.manual_seed(87)
    model = DetectorHead(24).eval()
    f = torch.randn(1, 160, 1024)
    s = torch.randn(1, 40, 4096)
    model.normalize(f[0], s[0])
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    inc = LiveHead(state)
    fast, slow = f[0].numpy(), s[0].numpy()
    with pytest.raises(ValueError):
        inc.step(fast[0])
    logits = model(f, s)[0].numpy()
    seq = np.stack([inc.step(v, slow[i // 4] if not i % 4 else None) for i, v in enumerate(fast)])
    np.testing.assert_allclose(seq, logits[..., 1:] - logits[..., :1], rtol=1e-5, atol=5e-6)


def test_backlog_and_reset():
    from detection.cadence.score import queued, scenario

    np.testing.assert_array_equal(
        queued([75, 8, 8, 8, 8, 8, 8, 8], [5, 3]), [75, 63, 51, 39, 27, 8, 8, 8]
    )
    np.testing.assert_array_equal(scenario(np.array([1, 1]), [44, 8]), [44, 32, 20, 8, 8, 8, 8, 8])


@pytest.mark.parametrize("hop,thin", [(20, False), (20, True), (80, False)])
def test_incremental_gate_matches_batch_and_never_carries_between_clips(hop, thin):
    from types import SimpleNamespace

    from detection.cadence.policy import Gate, predict

    x = np.random.default_rng(789).standard_normal((300, 15, 5)).astype("f")
    d = SimpleNamespace(
        hop=hop, off=np.array([0, 100, 200]), m=x, owners=np.repeat(np.arange(3), 100)
    )
    for mode in ("onset", "mixed", "broad", "deadline", "opening", "middle", "late"):
        rule = {"hop": hop, "threshold": 0.5, "mode": mode, "smooth": 0.22, "penalty": 1.0}
        events = predict(d, rule, thin=thin)
        for i in range(3):
            gate = Gate(rule, thin)
            hits = [
                v
                for j, m in enumerate(x[i * 100 : i * 100 + 100])
                if (v := gate.step(m, 20 + j * hop))
            ]
            assert hits == events[i]
            for k in range(1, 6):
                assert np.all(np.diff([t for c, t in hits if c == k]) >= 720)


@pytest.mark.parametrize("hop", [20, 80])
def test_thresholds_match_brute_force_after_cooldown(hop):
    from types import SimpleNamespace

    from detection.cadence.policy import cutoffs, fire

    rng = np.random.default_rng(20)
    scores = rng.normal(size=3000).astype("f").round(1)
    labels = rng.integers(1, 6, len(scores))
    d = SimpleNamespace(
        split="dev", hop=hop, off=np.arange(0, 3000, 100), owners=np.repeat(np.arange(30), 100)
    )
    rules = cutoffs(scores, labels, d, np.arange(len(scores)), {0, 4, 5, 16, 21, 120, 350})
    for limit, th in rules.items():
        assert sum(map(len, fire(scores, labels, d, th).values())) <= limit
        assert sum(map(len, fire(scores, labels, d, max(scores[scores < th])).values())) > limit
    d.split = "test"
    with pytest.raises(ValueError):
        cutoffs(scores, labels, d, np.arange(len(scores)), {5})


def test_gate_requires_correct_class_and_mute_until_end():
    from detection.cadence.score import Playback

    d = Playback.__new__(Playback)
    d.hop = 20
    d.rows = [
        {
            "kind": "target",
            "samples": 16000,
            "times": [[140, 450]],
            "labels": [1],
            "words": ["word"],
            "id": "x",
        }
    ]
    d.marks = {"x": [200]}
    d.lens = np.array([50])
    d.off = np.array([0])
    d.words = {0: [(1, 140, 450, 200)]}
    d.m = np.full((50, 15, 5), -5, "f")
    d.hours = {}

    def check(c, t, ext=240, grid=20):
        return d.playback({0: [[c, t]]}, 100, ext, np.full(50, 8.0), check=grid == 20, grid=grid)[
            "stats"
        ]

    assert check(1, 260)["accepted"] == 1
    assert check(1, 260)["full"] == 0
    assert check(1, 280)["matchedLate"] == 1
    assert check(1, 200)["matchedShort"] == 1
    assert check(2, 260)["unmatched"] == 1 and check(2, 260)["accepted"] == 0
    assert check(2, 260)["usable"] == 1
    ext = {"padding": 80, "threshold": -1.0}
    assert check(1, 200, ext)["accepted"] == 0
    d.m[19, 5, 0] = 1
    assert check(1, 200, ext)["accepted"] == 1
    d.words = {0: [(1, 140, 450, 190)]}
    d.marks = {"x": [190]}
    assert check(1, 260, grid=20)["accepted"] == 0
    assert check(1, 260, grid=10)["accepted"] == 1


@pytest.mark.parametrize("ms", [100, 250, 500])
@pytest.mark.parametrize("grid", [10, 20])
def test_20ms_pcm_matches_scored_spans_with_queueing(ms, grid):
    from detection.cadence.score import queued
    from detection.cadence.stream import render, stats

    pcm = np.arange(45013, dtype=np.int16)
    z = np.zeros((162, 15, 5), "f")
    ref = {"clips": [], "samples": len(pcm)}
    scorer = {"associate": lambda *_: {}}
    service = np.array([34.7, 8.5, 9.0, 4.0] * 41)[: len(z)]
    service[79] = 111.6
    waits = queued(service, [len(z)])
    events = [[2, 60], [2, 1480], [4, 1600], [2, 2720]]
    cfg = {"extension": {"padding": 160, "threshold": 1}}
    z[13:16, 5, 1] = 3.0
    z[85:106, 5, 3] = 2.0
    q = stats(ref, scorer, ms, cfg, events, z, waits, grid)
    assert q["unmatchedByTick"]["gap"] == 4
    assert q["cuts"] and q["cuts"][0][1] == 480
    delivered = render(pcm, ms, cfg, z, service, events, q["cuts"], grid)
    assert delivered["peakBufferMS"] <= ms + 20


def test_phase_diagnostic_keeps_all_words_including_cases_no_phase_catches():
    from detection.cadence.offsets import distribution

    def words(mask):
        return [{"accepted": x} for x in mask]

    phase = [
        {"words": words(row)} for row in ([1, 1, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 0, 1])
    ]
    assert distribution(phase, words([1, 0, 1, 0])) == {
        "phaseCounts": [1, 0, 1, 0, 2],
        "fastPasses": [1, 0, 0, 0, 1],
        "any": 3,
        "all": 2,
        "phaseSensitive": 1,
        "denseOnly": 1,
        "lostFromEvery": 1,
        "lostFromAny": 2,
    }


def test_clock_diagnostic_only_discards_off_phase_evidence():
    from detection.cadence.offsets import on_grid
    from detection.cadence.score import Playback

    d = Playback.__new__(Playback)
    d.hop = 20
    d.rows = [
        {"kind": "ordinary", "samples": 16000, "times": [], "labels": [], "words": [], "id": "x"}
    ]
    d.marks = {}
    d.lens = np.array([52])
    d.off = np.array([0])
    d.words = {}
    d.m = np.zeros((52, 15, 5), "f")
    d.m[21, 5, 0] = 4
    d.hours = {"ordinary": 1.0}
    orig = d.m
    cfg = {"ms": 250, "extension": {"padding": 160, "threshold": 2}}
    # Only 40 + 5 * 80 ms can extend this initial hold.
    r = on_grid(d, cfg, 8.0, 20, {0: [[1, 200]]}, d.m[:, 5], 1)
    assert r["clips"][0]["edits"] == [[0, 600]]
    assert d.m is orig
    r = on_grid(d, cfg, 8.0, 20, {0: [[1, 180]]}, d.m[:, 5], 0)
    assert r["clips"][0]["edits"] == [[0, 420]]
    assert d.m is orig


def test_artifacts_fail_closed_before_calibration(tmp_path, monkeypatch):
    from detection.cadence import artifacts

    monkeypatch.setattr(artifacts, "ROOT", tmp_path)
    monkeypatch.setattr(artifacts, "LOCK", tmp_path / "selection.json")
    assert artifacts.available("dev") == ("step8", "step12")
    with pytest.raises(FileNotFoundError):
        artifacts.available("test")
    with pytest.raises(ValueError):
        artifacts.available("train")


@pytest.mark.parametrize("delay", [20, 40, 60])
def test_waveform_shift_moves_every_boundary_including_missing_phone(delay):
    from types import SimpleNamespace

    from detection.cadence.shifted import translate

    item = {"samples": 6400, "times": [[0, 80], [240, 370]]}
    d = SimpleNamespace(
        rows=[item], marks={"example": [50, None]}, words={0: [(1, 0, 80, 50), (4, 240, 370, 240)]}
    )
    translate(d, delay)
    assert d.rows[0]["samples"] == 6400 + 16 * delay and item["samples"] == 6400
    assert d.marks["example"] == [50 + delay, None]
    assert d.rows[0]["times"] == [[delay, 80 + delay], [240 + delay, 370 + delay]]
    assert d.words[0] == [
        (1, delay, 80 + delay, 50 + delay),
        (4, 240 + delay, 370 + delay, 240 + delay),
    ]


def test_waveform_stress_uses_previously_seen_words_once():
    from detection.cadence.offsets import FIELDS
    from detection.cadence.shifted import summarize

    stats = dict.fromkeys(FIELDS, 1)
    variants = [
        {"words": [{"accepted": int(i < n)} for i in range(938)], "stats": stats}
        for n in (43, 65, 17, 31)
    ]
    result = summarize(variants)
    assert result["all"] == 17 and result["some"] == 48 and result["none"] == 938 - 65
    assert sum(result["counts"]) == 938


def test_failed_decisions_distinguish_compute_from_missing_evidence():
    from detection.cadence.audit import failures

    ws = [
        {"accepted": 1},
        {"accepted": 0, "t": None},
        {"accepted": 0, "t": 240, "p": 120, "a": 80, "latency": 172},
        {"accepted": 0, "t": 200, "p": 120, "a": 80, "latency": 132},
        {"accepted": 0, "t": 160, "p": 120, "a": 80, "latency": 92},
    ]
    assert failures(ws, 100, 10) == {
        "pass": 1,
        "unmatched": 1,
        "lateAtZero": 1,
        "serviceLate": 1,
        "short": 1,
    }
