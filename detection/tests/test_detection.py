"""No private files, real speech, Metal or downloads needed."""

from types import SimpleNamespace
from collections import Counter
import json

import numpy as np
import pytest
import torch

from detection.corpus import counts
from detection.tokens import Tracker, steps, clock_ms, recognize
from detection.gate import Rule, Gate, apply, threshold, sparse, calibration
from detection.score import measure, pair
from detection.states import index_batch, targets
from detection.head import Head, losses


def row(name="a", kind="target", n=16000):
    pos = kind == "target"
    return dict(
        id=name,
        labels=[1, 1] if pos else [],
        words=["fuck", "fucking"] if pos else [],
        times=[[80, 320], [720, 960]] if pos else [],
        kind=kind,
        samples=n,
        speaker="g",
        split="dev",
    )


def test_counts_repetitions_and_exact_spelling():
    assert counts(row(), ["fuck"]) == (1, 1)
    assert counts(row(), ["fucking", "fucking", "fucking"]) == (2, 1)


def test_gate_never_revokes_early_alarm_and_closes_at_boundary():
    tracker = Tracker()
    for piece, now in [
        (" Fu", 100),
        ("ck", 180),
        ("ing", 260),
        (" NOW", 420),
        (" shit", 600),
        ("ake", 680),
        (".", 760),
    ]:
        tracker.push(piece, now)
    assert tracker.finish(840) == dict(early=[[1, 180], [2, 600]], closed=[[1, 420]])


def test_respect_token_boundary_and_no_lookahead():
    tracker = Tracker()
    tracker.push(" fork ", 20)
    tracker.push("assholes", 100)
    tracker.push(" Damn", 180)
    assert tracker.finish(260) == dict(early=[[5, 180]], closed=[[5, 260]])
    assert recognize([(2, 0), (5, 1)], ["fu", "ck"], 8, 4) == dict(
        early=[[1, 660]], closed=[[1, 660]]
    )
    with pytest.raises(ValueError):
        recognize([(4, 0)], ["fuck"], 4, 1)


def test_chunk_end_clock_and_tail():
    assert [clock_ms(i, 4) for i in (0, 3, 4)] == [340, 340, 660]
    assert [clock_ms(i, 1) - 80 for i in (0, 1, 2)] == [20, 100, 180]
    for n in (1, 5119, 5120, 5121, 231897):
        assert steps(n) % 4 == 0
        assert 10240 <= 1280 * steps(n) - n < 15360


def test_no_matching_before_word_or_double_credit():
    assert pair(row(), [(1, 79), (1, 400), (1, 450), (2, 750), (1, 920)]) == {0: 400, 1: 920}
    assert pair(row(), [(1, 2000)]) == {}
    assert pair(row(), [(1, 740)]) == {0: 740}


def test_timing_denominator_and_controls():
    rows = [
        row(),
        row("b") | {"times": []},
        row("c", "ordinary", 57600000),
        row("d", "confusable", 28800000),
    ]
    preds = dict(a=[[1, 580], [1, 1221]], b=[[1, 201]], c=[[2, 21], [2, 1100]], d=[[3, 201]])
    d = measure(rows, preds)
    assert d["targets"] == 4 and d["hits"] == 3 and d["timed_targets"] == 2
    assert d["by500"] == 1 and d["by750"] == 2 and d["timed_hits"] == 2
    assert d["clean_rate"] == 2 and d["near_rate"] == 2
    assert measure(rows, preds, reserve=1)["by500"] == 0
    with pytest.raises(ValueError):
        measure(rows, preds | {"z": []})


def test_target_offsets_and_side_labels():
    y = targets(row(), 20)
    assert y[3, 0] == 0 and (y[4:7, 0] == 1).all() and (y[7:10, 1] == 1).all()
    assert (y[10:13, 2] == 1).all() and (y[12:15, 0] == 1).all()
    i, mask = index_batch(np.array([1, 3, 2]))
    np.testing.assert_array_equal(i[mask], np.arange(6))
    with pytest.raises(ValueError):
        targets(row() | {"times": [[1, 2], [3, 4]]}, 6)


@pytest.mark.parametrize("hits", [1, 2])
@pytest.mark.parametrize("discount", [0.0, 3.0, 50.0])
def test_sparse_gate_equals_incremental_and_resets_between_clips(hits, discount):
    rng = np.random.default_rng(114)
    starts = np.array([0, 21, 57, 58])
    data = SimpleNamespace(rows=[row(str(i)) for i in range(4)], offsets=starts)
    margin = rng.standard_normal((143, 3, 5)).astype("f")
    rule = Rule(0.7, hits, discount)
    all_at_once = apply(data, margin, rule)
    for i, x in enumerate(np.split(margin, starts[1:])):
        stream = Gate(rule)
        for frame in x:
            stream.push(frame)
        assert all_at_once[str(i)] == stream.alerts


def test_threshold_respects_ties_and_false_event_budget():
    v = np.array([9.0, 9.0, 7.0, 7.0, 6.0, 5.0], np.float32)
    c = np.zeros_like(v, dtype=int)
    offsets = np.arange(len(v))
    for budget, expected in [(0, 0), (1, 0), (2, 2), (3, 2), (5, 5)]:
        score = threshold(v, c, offsets, np.ones(len(v), bool), budget, 1, 0)
        out = sparse(v, c, offsets, Rule(score, 1, 0))
        assert sum(map(len, out.values())) == expected
    with pytest.raises(ValueError):
        list(calibration(SimpleNamespace(rows=[row() | {"split": "test"}]), v))


def test_classifier_is_causal_and_backpropagates():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    net = Head(width=32, drop=0).eval()
    x = torch.randn(4, 18, 2048)
    y = net(x)
    x2 = x.clone()
    x2[:, 10:] = torch.randn_like(x2[:, 10:]) * 8
    torch.testing.assert_close(y[:, :10], net(x2)[:, :10], rtol=0, atol=0)
    assert not torch.equal(y[:, 10:], net(x2)[:, 10:])
    labels = torch.as_tensor(np.stack([targets(row(), 18)] * 4))
    labels[1, 12:] = -100
    loss = losses(y, labels, torch.ones(6), torch.ones(3) / 3)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_verification_and_detection_keep_counts_separate(tmp_path, monkeypatch):
    from matchbox import podcast_report as progress
    from detection.progress import report
    from scripts.nv_listen import share_counts

    monkeypatch.setattr(progress, "DASHBOARD", tmp_path / "status.json")
    progress.live(evaluation={"total": 100}, verification={"done": 10})
    report(phase=2, done=12)
    timestamp = json.loads(progress.DASHBOARD.read_text())["evaluation"]["detection_updated"]
    report(replay_1_teacher_rtf=0.16)
    counts = {
        k: Counter(clips=4, recognized_before=3, still_recognized=2)
        for k in ("original", "candidate")
    }
    share_counts(counts, 4, finished=True)
    result = json.loads(progress.DASHBOARD.read_text())
    assert result["evaluation"]["total"] == 100 and result["evaluation"]["detection_done"] == 12
    assert result["evaluation"]["detection_updated"] == timestamp
    assert (
        result["verification"]["done"] == 10 and result["verification"]["recognized_candidate"] == 2
    )
    with pytest.raises(ValueError):
        report(sample="text")


def test_joint_stream_is_irrevocable_and_class_specific():
    from detection.gate import Merge, merge

    first = {"a": [[1, 260], [5, 420], [1, 1060]], "b": [[2, 180]]}
    second = {"a": [[1, 740], [5, 1140], [4, 1140]], "b": [[2, 180]]}
    assert merge(first, second) == {
        "a": [[1, 260], [5, 420], [1, 1060], [5, 1140], [4, 1140]],
        "b": [[2, 180]],
    }
    with pytest.raises(ValueError):
        merge(first, {})
    joint = Merge()
    joint.push([1, 180])
    with pytest.raises(ValueError):
        joint.push([1, 100])


def test_reserved_development_budget_counts_backstop():
    from detection.evaluate import combined_rule

    data = SimpleNamespace(
        rows=[row("b", "ordinary", 57600000), row()],
        lengths=np.array([120, 10]),
        offsets=np.array([0, 120]),
    )
    x = np.full((130, 3, 5), -10, np.float32)
    x[::10, 0, 0] = np.arange(13)
    r = combined_rule(data, x, Rule(1, 1, 0), {"b": [[2, 1000], [3, 500]], "a": []})
    assert len(apply(data, x, r)["b"]) == 4
    data.rows[0]["split"] = "test"
    with pytest.raises(ValueError):
        combined_rule(data, x, Rule(1, 1, 0), {})


def test_streaming_numpy_head_tracks_training_model():
    from detection.direct import Incremental, quantize

    torch.set_num_threads(1)
    torch.manual_seed(717)
    net = Head(32, 0).eval()
    raw = np.random.default_rng(4).standard_normal((80, 2, 1024)).astype("f")
    x = np.stack([quantize(x) for x in raw])
    engine = Incremental({k: v.numpy() for k, v in net.state_dict().items()})
    out = np.stack([engine.step(frame) for frame in x])
    with torch.no_grad():
        p = net(torch.from_numpy(x)[None])[0]
        target = (p[..., 1:] - p[..., :1]).numpy()
    np.testing.assert_allclose(out, target, atol=5e-6)
    assert [len(q) for q in engine.cache] == [2, 4]
    with pytest.raises(ValueError):
        quantize(raw)


@pytest.mark.parametrize("n", [1, 319, 320, 321, 1600, 5100, 33145])
def test_streaming_acoustics_and_end_of_file(n):
    from detection.acoustic import extract, OnlineMel
    from detection.signal import pcm
    import io

    rng = np.random.default_rng(826)
    x = rng.integers(-32768, 32768, n, dtype="<i2")
    buf = io.BytesIO(x.tobytes())
    chunks = list(pcm(lambda size: buf.read(2 * size)))
    assert len(chunks) == steps(n)
    inc = OnlineMel()
    y = np.stack([inc.step(b) for b in chunks])
    a = extract(x.astype(np.float32) / 32768)
    np.testing.assert_allclose(a, y, atol=1)
    assert np.count_nonzero(a != y) < max(2, y.size * 0.001)
    assert len(inc.tail) == 361
    assert not list(pcm(lambda size: b""))
    with pytest.raises(ValueError):
        list(pcm(lambda size: b"X"))


def test_tiny_incremental_parity_prefix_and_training():
    from detection.tiny_student import Small, augment, objective, EMBED
    from detection.tiny import IncrementalSmall
    from detection.acoustic import BINS, STAGES

    torch.set_num_threads(1)
    torch.manual_seed(3387)
    net = Small(0).eval()
    net.set_normalization(dict(mean=[74] * BINS, std=[52] * BINS))
    x = torch.randint(0, 256, (2, 39, 8, BINS), dtype=torch.uint8)
    logits, h = net(x)
    current = x.clone()
    current[:, 22:] = 1
    torch.testing.assert_close(net(current)[0][:, :22], logits[:, :22], atol=0, rtol=0)
    online = IncrementalSmall({k: v.numpy() for k, v in net.state_dict().items()})
    actual = np.stack([online.step(z) for z in x[0].numpy()])
    pred = logits[0].detach().numpy()
    np.testing.assert_allclose(actual, pred[..., 1:] - pred[..., :1], atol=6e-6)
    assert sum(len(buf) for buf in online.history.values()) == sum(2 * sum(d) for _, d in STAGES)
    aux = torch.nn.Linear(STAGES[-1][0], EMBED)
    p = augment(x.shape, np.random.default_rng(87), "cpu")
    y, h = net(x, p)
    labels = torch.randint(0, 6, (2, 39, 3))
    labels[0, 24:] = -100
    tgt = (logits.detach().half(), torch.randint(-127, 127, (2, 39, EMBED), dtype=torch.int8))
    w, r = torch.ones(6), torch.ones(3) / 3
    raw = objective(y, h, labels, w, r, aux, None, 1)
    extra = objective(y, h, labels, w, r, aux, tgt, 1)
    assert extra.item() > raw.item() > 0
    extra.backward()
    assert all(torch.isfinite(t.grad).all() for t in [*net.parameters(), *aux.parameters()])


def test_reject_non_training_teaching_data():
    from detection.distill import open_archive

    with pytest.raises(ValueError):
        open_archive(SimpleNamespace(labels=[], rows=[row()]))
    with pytest.raises(ValueError):
        open_archive(SimpleNamespace(labels=[1], rows=[row()]))


def test_paired_recording_groups_not_treated_as_independent_words():
    from detection.confidence import bootstrap

    groups = {
        f"r{i}": {
            "targets": 6,
            "hits": 4,
            "timed_targets": 5,
            "by500": 2,
            "clean_samples": 57600000,
            "clean_alarms": i,
        }
        for i in range(4)
    }
    first = {k: v | {"by500": 3} for k, v in groups.items()}
    out = bootstrap({"matchbox": {"groups": groups}, "balanced": {"groups": first}}, n_draws=500)
    assert out["groups"] == 4
    diff = out["paired"]["balanced-minus-matchbox"]
    assert diff["timely_pct"] == dict(low=20.0, high=20.0, value=20.0)
    assert diff["false_hour"]["value"] == 0.0
    with pytest.raises(ValueError):
        bootstrap({"a": {"groups": groups}, "b": {"groups": {"other": {}}}}, n_draws=10)


def test_weighted_gate_and_vectorized_head_match_live():
    from detection.direct import Incremental, batch_margin
    from detection.gate import WeightedRule

    net = Head(32, 0).eval()
    params = {k: v.numpy() for k, v in net.state_dict().items()}
    frames = np.random.default_rng(904).standard_normal((2, 130, 2048), dtype=np.float32)
    margins = batch_margin(params, frames)
    rule = WeightedRule(-3.6, 2, 4.0)
    data = SimpleNamespace(rows=[row("one"), row("two")], offsets=np.array([0, 130]))
    got = apply(data, margins.reshape(-1, 3, 5), rule)
    for key, x, target in zip(["one", "two"], frames, margins, strict=True):
        engine = Incremental(params)
        live = Gate(rule)
        actual = np.stack([engine.step(frame) for frame in x])
        np.testing.assert_allclose(actual, target, atol=5e-6)
        for y in actual:
            live.push(y)
        assert got[key] == live.alerts
    with pytest.raises(ValueError):
        WeightedRule(0.3, 1, 3.0)


def test_stream_cost_includes_queue_and_never_credits_pre_onset():
    r = row()
    events = {"a": [[1, 79], [1, 580], [1, 1201]]}
    stats = measure([r], events, compute={"a": {79: 20.0, 580: 2.0, 1201: 3.0}})
    assert stats["timed_hits"] == 2 and stats["by500"] == 1
    assert stats["measured_compute"]
    with pytest.raises(ValueError):
        measure([r], events, reserve=1, compute={})
    with pytest.raises(ValueError):
        measure([r], events, compute={"a": {580: -3}})


def test_bounded_replay_clock_and_padding():
    from detection.replay import chunks, process, stats

    class Mock:
        def __init__(self):
            self.i = 0

        def step(self, block):
            assert len(block) == (320 if self.i == 0 else 1280)
            t = 20 + self.i * 80
            self.i += 1
            return [[2, t]] if self.i in (1, 12) else []

    x = np.zeros(16000, np.float32)
    assert sum(len(c) for c in chunks(x)) == steps(len(x)) * 1280 - 960
    v, t, costs = process(x, Mock, ["head"])
    assert v["head"] == [[2, 20], [2, 900]]
    assert set(t) == {20, 900} and stats(costs)["steps"] == steps(16000)

    class Bad:
        def step(self, block):
            return [[1, 0]]

    with pytest.raises(ValueError):
        process(x, Bad, ["head"])
