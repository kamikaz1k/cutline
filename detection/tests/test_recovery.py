"""Deterministic checks on synthetic audio and short numerical sequences."""

import numpy as np
import pytest
import torch

from detection.earlybird_stream import block_stream
from detection.recovery.dataset import Dataset
from detection.recovery.fit import create, held_out
from detection.recovery.model import HEADS, VARIANTS, Verifier, targets, verifier_loss
from detection.recovery.spectrum import spectral


@pytest.mark.parametrize("phase", [40, 60, 80])
def test_spectral_clocks(phase):
    x = np.random.default_rng(71).standard_normal(5183).astype("f") * 0.1
    a = spectral(block_stream(x, 8))
    b = spectral(block_stream(x, 8, phase))
    move = phase // 20 - 1
    np.testing.assert_array_equal(a.reshape(-1, 28)[move:], b.reshape(-1, 28)[:-move])
    x[2750:] = 0
    np.testing.assert_array_equal(a[:2], spectral(block_stream(x, 8))[:2])


def sample():
    rng = np.random.default_rng(11)
    lens = np.array([20, 16, 12, 24, 16, 8], dtype=np.int16)
    n = int(lens.sum())
    src = {
        "0_lengths": lens,
        "0_fold": np.array([0, 2, 1, 2, 1, 0], np.int8),
        "0_kind": np.array([0, 2, 0, 1, 1, 2], np.int8),
        "0_phase": np.array([40, 60, 80, 40, 60, 80], np.int16),
        "0_events": np.array([[1, 3, 40, 420, 205], [5, 2, 60, 250, 60]]),
        "0_x": rng.integers(-100, 100, (2, n, 1920), dtype=np.int8),
        "0_sound": rng.integers(-100, 100, (2, n, 112), dtype=np.int8),
        "0_y": rng.integers(0, 6, (2, n, 8), dtype=np.int8),
    }
    d = Dataset(n, "cpu")
    d.add(src, 0)
    return d


def test_targets_collisions_and_clocks():
    y = targets(
        np.array([12]), np.array([[0, 2, 40, 400, 155], [0, 1, 210, 550, 250]]), np.array([80])
    )
    assert y.shape == (2, 12, 4)
    assert y[0, 1, 0] == 0 and y[1, 1, 0] == 2
    assert y[0, 4, 0] == -100 and y[0, 4, 3] == -100
    assert y[0, 5, 3] == 1 and y[0, 11, 3] == 0


def test_fold_scaling_and_predictions():
    d = sample()
    for fold in range(3):
        fit = d.plan(fold)[0]
        held = d.plan(fold, True)[0]
        a, b = fit.idx[fit.valid], held.idx[held.valid]
        assert len(a) + len(b) == d.ticks and not set(a.tolist()).intersection(b.tolist())
        assert torch.isin(fit.idx, a).all() and torch.isin(held.idx, b).all()
        baseline = d.normalize("x", fold)
        d.x[:, b] = 42
        for orig, changed in zip(baseline, d.normalize("x", fold), strict=True):
            torch.testing.assert_close(orig, changed, rtol=0, atol=0)
        net, _ = create(d, "fold" + str(fold), fold)
        assert torch.isnan(d.scores[:, b]).all()
        summary = held_out(d, net, fold)
        assert torch.isfinite(d.scores[:, b]).all() and summary["clips"] == 2
    assert torch.isfinite(d.scores).all()
    _, y, _ = d.batch(d.plan()[0], 1, False)
    assert torch.all(y[~d.plan()[0].valid] == -100)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_suffix_and_disabled_channels(variant):
    torch.manual_seed(88)
    model = Verifier(variant).eval()
    z = [torch.randn(3, 24, 8, 5), torch.randn(3, 24, 1920), torch.randn(3, 24, 112)]
    with torch.inference_mode():
        result = model(*z)
        for x, key in zip(z, ["scores", "x", "sound"], strict=True):
            if key not in VARIANTS[variant]:
                x.add_(100)
        torch.testing.assert_close(result, model(*z), atol=0, rtol=0)
        for x in z:
            x[:, 10:] = torch.randn_like(x[:, 10:])
        torch.testing.assert_close(result[:, :10], model(*z)[:, :10], atol=0, rtol=0)
        assert result.shape == (3, 24, HEADS, 6)


def test_generated_gradient_and_ignored_tail():
    model = Verifier("all").train()
    d = sample()
    d.scores.normal_()
    values, y, kind = d.batch(d.plan()[0], 1, False)
    pred = model(*values)
    params = [y, torch.ones(6), torch.ones(HEADS) / HEADS, kind]
    loss = verifier_loss(pred, *params)
    modified = pred.detach().clone()
    modified[~d.plan()[0].valid] = 42
    torch.testing.assert_close(loss, verifier_loss(modified, *params))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_portable_stream(variant):
    from detection.recovery.native import Stream

    torch.manual_seed(11)
    net = Verifier(variant).eval()
    d = sample()
    net.normalize({k: d.normalize(k) for k in ["x", "sound"]})
    x, s = d.x[:1], d.sound[:1]
    m = torch.randn(1, d.ticks, 8, 5) * 4 - 8
    with torch.inference_mode():
        z = net(m, x, s)
    ref = (z[..., 1:] - z[..., :1])[0].numpy()
    stream = Stream({k: v.numpy() for k, v in net.state_dict().items()}, variant)
    args = [a[0].numpy() for a in (m, x, s)]
    pred, costs = stream.push(*args, timing=True)
    assert costs.min() > 0
    np.testing.assert_allclose(pred, ref, rtol=1e-5, atol=2e-5)
    stream.reset()
    actual = np.concatenate(
        [stream.push(*(v[j : j + 1] for v in args))[0] for j in range(len(pred))]
    )
    np.testing.assert_array_equal(pred, actual)
    stream.reset()
    np.testing.assert_array_equal(stream.push(*args)[0], actual)


def test_calibration_counts_alerts_not_ticks():
    from detection.recovery.decision import bounded, select

    # First three scores share a cooldown. A second clip restarts the clock.
    scores = np.array([8.0, 9.0, 7.0, 3.0, 4.0, 6.0, 5.0], np.float32)
    ix = np.array([0, 1, 8, 9, 10, 12, 28])
    owners = np.array([0] * 12 + [1] * 18)
    labels = np.ones(7, dtype=np.int8)
    cutoff = bounded(scores, labels, ix, owners, np.zeros(2), 2, 0)
    keep = scores >= cutoff
    assert 5 < cutoff < 6
    assert select(labels[keep], ix[keep], owners, np.array([0, 12])) == {0: [[1, 20]], 1: [[1, 20]]}


def test_queue_backlog_is_reset_at_clip_boundaries():
    from detection.recovery.grading import pending

    assert list(pending(np.array([150.0, 40.0, 100.0, 4.0, 3.0]), [3, 2])) == [
        150.0,
        110.0,
        130.0,
        4.0,
        3.0,
    ]


@pytest.mark.parametrize(
    "name", ["early20", "middle", "final", "both", "sound", "cross", "combined"]
)
def test_separate_layer_inputs(name):
    from detection.recovery.probe_fit import Probe

    m = Probe(name).eval()
    z = [torch.randn(1, 16, 8, 5), torch.randn(1, 16, 2048), torch.randn(1, 16, 112)]
    with torch.inference_mode():
        first = m(*z)
        if "scores" not in m.groups:
            z[0].fill_(100.0)
        if "sound" not in m.groups:
            z[2].fill_(20.0)
        if name == "final":
            z[1][:, :, :1024].fill_(-10.0)
        if name == "middle":
            z[1][:, :, 1024:].fill_(-30.0)
        if name == "early20":
            z[1][:, :, 1920:].fill_(40.0)
        for p in z:
            p[:, 6:] = 101.0
        torch.testing.assert_close(first[:, :6], m(*z)[:, :6], atol=0, rtol=0)


@pytest.mark.parametrize("shape", ["broad", "window", "joint", "wait", "base"])
def test_incremental_gate_matches_batch_at_each_clip_boundary(monkeypatch, shape):
    from types import SimpleNamespace

    from detection.recovery import decision, live

    rule = {"kind": "joint", "smoothing": 0.17, "early": -0.15, "mid": 0.1, "recovery": -0.2}
    for module in (decision, live):
        monkeypatch.setattr(module, "adaptive", lambda ms: {"rule": rule})
    cfg = {
        "ms": 250,
        "shape": shape,
        "mix": 0 if shape == "base" else (1 if shape == "wait" else 0.5),
        "penalty": 1,
        "threshold": 1,
        "original": 1.75 if shape == "joint" else None,
    }
    lengths = [25, 4, 19]
    rng = np.random.default_rng(848)
    d = SimpleNamespace(
        m=rng.standard_normal((sum(lengths), 8, 5), dtype="f"),
        off=np.cumsum([0, *lengths[:-1]]),
        owners=np.repeat(np.arange(3), lengths),
    )
    z = rng.standard_normal((sum(lengths), 12, 5), dtype="f")
    expected = decision.apply(d, z, cfg)
    gate = live.Gate(cfg)
    actual = {}
    for j, i in enumerate(d.owners):
        if j == d.off[i]:
            gate.reset()
        tick = 20 + 80 * (j - d.off[i])
        alert = gate.push(d.m[j], z[j], tick)
        if alert:
            actual.setdefault(i, []).append(alert)
        if j == 16:
            # Changing the suffix cannot move a warning already emitted.
            altered = z.copy()
            altered[17:] = 31
            assert actual.get(0, []) == [
                e for e in decision.apply(d, altered, cfg).get(0, []) if e[1] <= tick
            ]
    assert actual == expected


def test_control_budgets_are_separate_and_late_cuts_are_not_passes():
    from detection.recovery.evaluate import differences

    def case(opened, ordinary, confusable):
        keys = [
            "ordinaryMS",
            "confusableMS",
            "extraMS",
            "unmatched",
            "ordinaryCuts",
            "confusableCuts",
        ]
        stats = dict.fromkeys(keys, 0)
        stats.update(
            open=sum(opened),
            matched=2 - sum(opened),
            accepted=0,
            pastMS=60,
            ordinary=ordinary,
            confusable=confusable,
        )
        return {
            "stats": stats,
            "words": [
                {
                    "clip": i,
                    "index": 0,
                    "label": 1,
                    "word": "test",
                    "a": 0,
                    "b": 200,
                    "p": 30,
                    "open": v,
                    "matchedOverlap": 1 - v,
                    "matched": 1 - v,
                    "full": 0,
                    "usable": 0,
                    "accepted": 0,
                    "audibleMS": 200 if v else 80,
                    "pastMS": 30,
                }
                for i, v in enumerate(opened)
            ],
        }

    a = case([1, 0], 7, 4)
    b = case([0, 1], 5, 5)
    d = differences(a, b)
    assert not d["within"] and d["net"] == 0
    assert d["rescued"] == d["newOpen"] == d["halfMuted"] == 1
    assert d["rescuedPass"] == d["netPass"] == 0
    assert differences(a, case([0, 0], 7, 4))["within"]


def test_paired_resampling_keeps_groups_intact():
    from detection.recovery.evaluate import resample

    # One linked group and its paired difference are resampled as one unit.
    s = resample({"a": np.array([4, 8, -4])}, ["plus", "minus"], 11, draws=23)
    assert s == {"groups": 1, "plus": [2, 2], "minus": [-1, -1]}


def test_removing_one_group_keeps_paired_targets_intact():
    from detection.recovery.audit import contrast

    rows = [{"group_known": True, "kind": "target", "speaker": g} for g in "aaaabbccd"]

    def example(i, covered):
        return {
            "clip": i,
            "index": 0,
            "word": "x",
            "label": 1,
            "a": 10,
            "p": 20,
            "b": 210,
            "accepted": covered,
            "matched": covered,
            "open": 1 - covered,
            "pastMS": 190 * (1 - covered),
        }

    old = [example(i, int(i == 4)) for i in range(len(rows))]
    new = [example(i, int(i < 4 or i == 8)) for i in range(len(rows))]
    out = contrast(rows, old, new)
    assert out["groups"] == 4 and out["biggest"] == [4, 2, 2]
    assert out["totals"][:3] == [9, 4, 4] and out["rest"][:3] == [1, 1, 1]
    assert out["leaveOneLower"][1] == 0 and out["leaveOneUpper"][1] == 5
    assert out["win"][:2] == [2, 2] and out["loss"][:2] == [1, 1]


def test_recovery_runner_obeys_clip_clock():
    from detection.recovery.stream import Stream

    detector = object.__new__(Stream)
    detector.j = 0
    detector.model = detector.mx = None
    with pytest.raises(ValueError, match="clock"):
        detector.push(np.zeros(1280, dtype="f"), 100)
    with pytest.raises(ValueError, match="clock"):
        detector.push(np.zeros(320, dtype="f"), 20)


def test_review_queue_ignores_tail_and_enforces_split():
    from detection.recovery.hard_negatives import peak, rank

    x = np.zeros((8, 8, 5), dtype="f")
    x[3, 0, 1] = x[3, 6, 1] = 3
    x[6, 1, 3] = x[6, 7, 3] = 10
    result = peak(x, 20, 16 * 400)
    assert result == {"tick": 260, "phase": 20, "label": 2, "margin": 3, "early": True}
    assert peak(x, 60, 16 * 40) is None
    item = {"split": "train", "kind": "ordinary", "class": "classA", "fold": 0, "best": result}
    samples = [dict(item, id=i, recording="a" if i < 3 else "b") for i in range(4)]
    assert [r["id"] for r in rank(samples)] == [0, 1, 3]
    for bad in [dict(item, split="test"), dict(item, split="dev"), dict(item, kind="target")]:
        with pytest.raises(ValueError):
            rank([bad])


def test_review_timing_uses_available_ticks_only():
    from detection.recovery.cue_timing import coincides

    hit, expected = coincides([20], 100, 20, 16 * 500)
    assert hit == 1 and expected == pytest.approx(4 / 7)
    assert coincides([420], 100, 20, 16 * 500)[0] == 0
    with pytest.raises(ValueError):
        coincides([420], 580, 20, 16 * 500)


def test_continuous_audit_joins_by_clip_and_checks_boundaries():
    from detection.recovery.stream_audit import corresponding, summarize

    rows = [{"id": "c1", "kind": "ordinary"}, {"id": "c2", "kind": "target"}]
    event = {"a": 1350, "first": 1400, "b": 1540, "label": 2, "word": "test"}
    clip = {"clip": "c2", "kind": "target", "a": 1250, "events": [event]}
    selected = corresponding(rows, {"clips": [clip]})
    stats = {"accepted": 1, "open": 0, "full": 0, "pastMS": 0, "matched": 1}
    w = dict(stats, clip=1, index=0, a=100, b=290, p=150, label=2, word="test")
    assert summarize([w], selected) == stats
    for errors in ([], [w, w], [dict(w, p=149)], [dict(w, word="other")], [dict(w, clip=0)]):
        with pytest.raises(AssertionError):
            summarize(errors, selected)
    with pytest.raises(AssertionError):
        corresponding(rows, {"clips": [clip, clip]})
