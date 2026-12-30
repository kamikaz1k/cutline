"""Synthetic checks for shared input preparation and deferred loss reporting."""

import random
from types import SimpleNamespace

import pytest
import torch

from matchbox import prepared
from matchbox.features import FeatureCache
from matchbox.model import Matchbox, SPAN
from matchbox.train import batch, build_features, optimizer, run_batches


def examples(count):
    out = []
    rng = torch.Generator().manual_seed(334)
    for i in range(count):
        width = 75 + i * 9
        x = torch.randn((64, width + SPAN - 1), generator=rng).half()
        y = torch.zeros(width, dtype=torch.int8)
        if i % 2:
            y[10:19] = 1
        teacher = [torch.ones_like(y)] if i % 3 else []
        out.append((x, y, *teacher))
    return out


def test_prepared_roundtrip(tmp_path):
    source = examples(12)
    disk = FeatureCache(tmp_path, tmp_path / "frames.f16")
    rows = [(disk.add(x), *tensors) for x, *tensors in source]
    disk.close()
    prepared.write(tmp_path, "same", [rows[:9], list(reversed(rows[9:]))])
    with pytest.raises(ValueError, match="recipe"):
        prepared.read(tmp_path, "different")
    stream, (train, dev) = prepared.read(tmp_path, "same")
    try:
        assert len(train) == 9 and len(dev) == 3
        for left, right in zip(source, train + list(reversed(dev)), strict=True):
            x, *labels = right
            assert torch.equal(x.crop(0, x.frames), left[0])
            for a, b in zip(left[1:], labels, strict=True):
                assert torch.equal(a, b)

        def draw(items):
            torch.manual_seed(5)
            random.seed(7)
            return batch(items, [1, 4, 8, 2], 100, True, 0.85)

        for a, b in zip(draw(source), draw(train), strict=True):
            assert torch.equal(a, b)
    finally:
        stream.close()
    with (tmp_path / "frames.f16").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        prepared.read(tmp_path, "same")


def test_fingerprint_binds_features_and_excludes_training_only_settings(tmp_path):
    path = tmp_path / "one.wav"
    path.write_bytes(b"one")
    rows = [dict(path=path)]
    args = SimpleNamespace(
        data=[tmp_path],
        normalize=False,
        agc=False,
        seed=2,
        right=24,
        augment=1,
        teacher=0.12,
        skip_podcast_teacher=False,
        real_copies=1,
        context_copies=0,
        interview_copies=0,
        podcast_copies=1,
        voice_copies=0,
        threads=3,
    )

    def value():
        return prepared.key(args, rows, [], build_features)

    ref = value()
    args.gate_loss = 0.1
    args.lr_scale = 0.05
    assert value() == ref
    args.right = 30
    assert value() != ref
    args.right = 24
    args.podcast_copies = 0
    assert value() != ref
    args.podcast_copies = 1
    path.write_bytes(b"changed audio")
    assert value() != ref


def test_feature_reuse_excludes_only_appended_podcast_copies(tmp_path, monkeypatch):
    samples = examples(12)
    cache = FeatureCache(tmp_path, tmp_path / "frames.f16")
    rows = [(cache.add(x), *ys) for x, *ys in samples]
    cache.close()
    prepared.write(tmp_path, "24-1", [rows[:10], rows[10:]])
    config = SimpleNamespace(prepared=tmp_path, podcast_copies=0, right=24)
    monkeypatch.setattr(prepared, "key", lambda arg, *_: f"{arg.right}-{arg.podcast_copies}")
    train = [dict(source="NaturalVoices", events=[1])] * 2
    train += [dict(source="other", events=[1]), dict(source="NaturalVoices", events=[])]
    handle, (reduced, dev) = prepared.for_training(config, train, [], build_features)
    try:
        assert len(reduced) == 8 and len(dev) == 2
        assert torch.equal(reduced[-1][0].crop(0, 2), samples[7][0][:, :2])
        assert torch.equal(dev[0][0].crop(0, 2), samples[10][0][:, :2])
    finally:
        handle.close()
    config.right = 30
    with pytest.raises(ValueError, match="recipe"):
        prepared.for_training(config, train, [], build_features)


@pytest.mark.parametrize("early", [0.0, 0.1])
def test_pipeline_preserves_updates_and_completion(early):
    rows = examples(9)

    def trial(pipeline):
        random.seed(6)
        torch.manual_seed(5)
        args = SimpleNamespace(
            teacher=0.12,
            width=88,
            batch=4,
            lr_scale=0.16,
            gate_loss=early,
            epochs=2,
            device="cpu",
            focus=0.85,
            right=24,
            pipeline=pipeline,
        )
        model = Matchbox()
        opt, head, _, weight = optimizer(model, args)
        history = []
        progress = SimpleNamespace(step=lambda *a: history.append(a))
        summary = run_batches(model, head, opt, weight, rows, list(range(9)), args, True, progress, 1)
        assert [h[2] for h in history] == [1, 2, 3]
        assert history[-1][3] == summary[0] / 9
        return history, list(model.state_dict().values()) + list(head.state_dict().values())

    first, p = trial(False)
    second, q = trial(True)
    assert first == second
    for a, b in zip(p, q, strict=True):
        assert torch.equal(a, b)


def test_parallel_scoring_preserves_every_position(monkeypatch):
    from matchbox import selection

    rows = list(range(261))
    layer = torch.nn.Linear(2, 3).eval()

    @torch.inference_mode()
    def predict(data, model, *_):
        for item in data:
            yield item, model(torch.tensor((0.5, item + 2.0)))

    monkeypatch.setattr(selection, "scores", predict)
    serial = selection.ordered_scores(rows, layer, None, 24, 1)
    parallel = selection.ordered_scores(rows, layer, None, 24, 3)
    for i, ((a, x), (b, y)) in enumerate(zip(serial, parallel, strict=True)):
        assert i == a == b and torch.equal(x, y)
    with pytest.raises(ValueError, match="evaluation model"):
        list(selection.ordered_scores(rows, layer.train(), None, 24, 3))
