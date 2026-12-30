import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from matchbox.data import example, records
from matchbox.evaluate import detect, match, metrics, union
from matchbox.model import HOP, SPAN, MFCC, WEIGHTS, Matchbox, pretrained, restore
from matchbox.spatial import Valid
from matchbox.stream import BLOCK, Gate, Policy, Playout, Scores, Event, interval, replay

torch.set_num_threads(1)
ROOT = Path("artifacts/matchbox")
requires_base = pytest.mark.skipif(
    not WEIGHTS.exists(), reason="Optional Matchbox weights missing. See scripts/setup_matchbox.sh"
)


@requires_base
def test_pretraining_loaded_and_head_is_new():
    state = pretrained()
    model = Matchbox()
    model.initialize(state)
    assert sum(w.numel() for w in model.blocks.parameters()) == 73344
    assert sum(w.numel() for w in model.head.parameters()) == 774
    assert torch.equal(model.blocks[1].main[1].weight, state["encoder.encoder.1.mconv.1.conv.weight"])
    del state["encoder.encoder.0.mconv.0.conv.weight"]
    with pytest.raises(RuntimeError):
        model.initialize(state)


@pytest.mark.parametrize("views", [1, 6])
@requires_base
def test_apple_rewrite_logits(views):
    torch.manual_seed(58)
    m = Matchbox()
    m.initialize(pretrained())
    m.eval()
    x = torch.randn(2, 64, views, 110)
    expected = m(x.permute(0, 2, 1, 3).reshape(-1, 64, 110)).reshape(2, views, 6, 2).mean(1)
    actual = Valid(copy.deepcopy(m)).eval()(x)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("views,right", [(1, 30), (1, 13), (6, 24), (1, 0)])
@requires_base
def test_streaming_equals_dense_and_obeys_deadline(views, right):
    torch.manual_seed(410)
    model = Matchbox().eval()
    front = MFCC(pretrained(), normalize=True)
    if views == 6:
        front.multiview()
    audio = np.random.default_rng(45).normal(0, 0.02, 8061).astype(np.float32)
    x, y = example({"events": []}, front, right, audio)
    assert x.shape[-1] == len(y) + SPAN - 1
    expected = model(x.reshape(-1, 64, x.shape[-1])).mean(0).softmax(0).T.detach().numpy()
    detector = Scores(model, front, right)
    stream = np.pad(audio, (0, 16000))
    actual = []
    for start in range(0, len(stream) - BLOCK + 1, BLOCK):
        result = detector.push(stream[start : start + BLOCK])
        if result is not None:
            end = (len(actual) + 1 + right) * HOP + 200
            assert start < end <= start + BLOCK
            actual.extend(result)
        if len(actual) >= len(y):
            break
    np.testing.assert_allclose(actual[: len(y)], expected, rtol=2e-4, atol=1e-5)


def test_gate_and_partial_deadline():
    gate = Gate(Policy())
    for frame in range(4):
        gate.push(frame, 340 + 20 * (frame // 2), np.array([0.01, 0.96, 0.02, 0.01, 0, 0]))
        assert len(gate.events) == (1 if frame >= 2 else 0)
    e = gate.events[0]
    assert interval(e, gate.policy, 300) == (70, 150)
    assert interval(e, gate.policy, 50)[0] >= interval(e, gate.policy, 50)[1]
    assert interval(e, gate.policy, 750)[0] == 0


def test_playout_only_replaces_unreleased_and_merges():
    src = np.ones(960, np.float32)
    b = Playout(20, "mute")
    a = b.push(src[:640], [])
    c = b.push(src[640:], [(5, 30), (25, 42)])
    d = b.push(np.zeros(320, np.float32), [])
    expected = src.copy()
    expected[320:672] = 0
    np.testing.assert_array_equal(np.concatenate([a, c, d]), expected)
    assert b.intervals == [[320, 672]]


def test_match_requires_correct_class_and_one_to_one():
    one = Event(1, 10, 460, 0.95, 56)
    assert len(match([(100, 300, 1), (310, 570, 1)], [one])) == 1
    assert not match([(100, 300, 2)], [one])
    assert union([(0, 40), (5, 20), (40, 80), (99, 75)]) == [[0, 80]]
    row = dict(
        events=[dict(word="fuck", start=0.1, end=0.3), dict(word="fuck", start=0.31, end=0.57)],
        seconds=1.0,
    )
    out = metrics([(row, [one])], Policy(), delays=[0, 750])
    assert out["matched"] == 1
    assert out["delays"][750]["fully_masked"] == 2
    assert out["delays"][750]["matched_full"] == 1
    assert out["delays"][0]["leaked_ms"] == 360


def test_silence_and_empty_metrics():
    report = metrics([({"events": [], "seconds": 5.0}, [])], Policy())
    assert report["recall"] is None
    assert report["delays"][500]["false_per_hour"] == 0
    assert not detect(np.tile([1, 0, 0, 0, 0, 0], (15, 1)), 24, Policy())


@pytest.mark.parametrize("length", [1, 319, 320, 321, 6461])
@requires_base
def test_flush_length_and_no_unmasked_changes(length):
    audio = np.linspace(-0.05, 0.05, length, dtype=np.float32)
    model = Matchbox().eval()
    with torch.no_grad():
        model.head[1].weight.zero_()
        model.head[1].bias.zero_()
        model.head[1].bias[2] = 20
    out, report = replay(audio, model, MFCC(pretrained()), 24, Policy(), 500, "mute")
    assert len(out) == length
    if length <= 320:
        assert not report["events"]
        np.testing.assert_array_equal(out, audio)
    else:
        assert np.count_nonzero(out) == 0


def test_split_integrity():
    for name in ("kokoro", "libri", "cv-adapt"):
        if not (ROOT / name).exists():
            pytest.skip("Full corpus not downloaded")
        rows = [list(records(ROOT / name, s)) for s in ("train", "dev", "test")]
        assert all(rows)
        for i, part in enumerate(rows):
            other = [r for rest in rows[i + 1 :] for r in rest]
            for key in ("path", "speaker"):
                assert not {r[key] for r in part if r[key]} & {r[key] for r in other if r[key]}
            if name == "kokoro":
                assert not {r["text"] for r in part} & {r["text"] for r in other}


def test_demo_streaming_matches_sweep():
    path = Path("models/matchbox/detector.pt")
    if not path.exists():
        pytest.skip("Final checkpoint not installed")
    model, front, right = restore(path)
    audio, rate = sf.read("apple/Assets/Example.wav", dtype="float32")
    assert rate == 16000
    audio = audio[:64001]
    x, _ = example(dict(events=[]), front, right, audio)
    scores = model(x[None])[0].softmax(0).T.detach().numpy()
    policy = Policy(0.90, 5)
    events = detect(scores, right, policy)
    out, report = replay(audio, model, front, right, policy, 500, "mute")
    assert [(e.frame, e.end_frame) for e in events] == [
        (e["frame"], e["end_frame"]) for e in report["events"]
    ]
    masks = union(
        (a * 16, min(len(audio), b * 16)) for a, b in (interval(e, policy, 500) for e in events)
    )
    for lo, hi in masks:
        assert np.count_nonzero(out[lo:hi]) == 0
    assert masks == [[round(a * rate), round(b * rate)] for a, b in report["masks_s"]]


@requires_base
def test_stereo_call_chunked_matches_full_waveform(tmp_path):
    from matchbox.evaluate import call_scores, dense_probs
    from scipy.signal import resample_poly

    torch.manual_seed(43)
    model = Matchbox().eval()
    front = MFCC(pretrained()).multiview()
    x = np.random.default_rng(320).normal(0, 0.10, (7 * 48000 + 319, 2)).astype(np.float32)
    file = tmp_path / "call.wav"
    sf.write(file, x, 48000, subtype="FLOAT")
    mono = resample_poly(x.mean(axis=1), 16000, 48000)
    with torch.inference_mode():
        expected = dense_probs(example({"events": []}, front, 24, mono)[0], model)
        actual = call_scores(file, model, front, 24, seconds=2)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("delay", [0, 100, 150, 165, 180, 250, 500, 750])
def test_each_extension_must_also_beat_deadline(delay):
    from matchbox.stream import proposals

    policy = Policy(0.9, 3)
    gate = Gate(policy)
    buffer = Playout(delay, "mute")
    audio = np.ones(16000, dtype=np.float32)
    out = []
    for block in range(50 + (delay + 19) // 20 + 2):
        seen = 20 * (block + 1)
        ranges = []
        if 280 <= seen < 720:
            for j in (0, 1):
                i = (seen - 280) // 10 + j
                scores = [1, 0, 0, 0, 0, 0] if 13 <= i <= 15 else [0, 1, 0, 0, 0, 0]
                event = gate.push(i, seen, np.array(scores))
                if event:
                    ranges.append(interval(event, policy, delay, seen))
        out.append(buffer.push(np.ones(320, np.float32), ranges))
    expected = audio.copy()
    for e in gate.events:
        for a, b in proposals(e, policy, delay):
            if a < b:
                expected[16 * a : 16 * b] = 0
    actual = np.concatenate(out)[: len(audio)]
    np.testing.assert_array_equal(actual, expected)
    if delay <= 150:
        np.testing.assert_array_equal(actual, audio)
    if delay >= 500:
        assert np.count_nonzero(actual[:8800]) == 0


def test_real_interviews_speaker_split_and_timings():
    from matchbox.interviews import DEV, TEST, STORE, dcb_words, partition
    import zipfile

    if not (STORE / "dcb.zip").exists():
        pytest.skip("Optional research interview metadata not installed")
    speakers = []
    with zipfile.ZipFile(STORE / "dcb.zip") as archive:
        for keys in (DEV, TEST):
            group = set()
            for key in keys:
                f = next(f for f in archive.namelist() if f.endswith("/" + key + ".TextGrid"))
                named, words = dcb_words(archive.read(f).decode())
                group.update(named)
                rows = list(partition(sf.info(STORE / (key + ".flac")).duration, words))
                decoded = [
                    (round(a + w["start"], 4), w["word"]) for a, b, events in rows for w in events
                ]
                assert decoded == [(round(w["start"], 4), w["word"]) for w in words]
            speakers.append(group)
    assert all(speakers) and speakers[0].isdisjoint(speakers[1])


def test_teacher_and_unsupervised_batch():
    from matchbox.teacher import character_frames
    from matchbox.train import batch

    ids = np.array([0, 3, 0, 0, 0, 0, 0, 2])
    chars = torch.from_numpy(character_frames(ids, 17)).long()
    assert chars[3] == 3 and chars[9] == 0 and chars[15] == 2
    x = torch.rand(64, SPAN + 16)
    y = torch.zeros(17, dtype=torch.long)
    xb, yb, aux = batch([(x, y, chars), (x, y)], [0, 1], 32, False)
    assert xb.shape == (2, 64, SPAN + 31) and yb.shape == aux.shape == (2, 32)
    assert torch.equal(aux[0, :17], chars) and (aux[0, 17:] == -100).all() and (aux[1] == -100).all()


def test_excess_masks_merge_overlapping_references():
    row = dict(
        events=[dict(word="shit", start=0.05, end=0.25), dict(word="fuck", start=0.15, end=0.3)],
        seconds=0.5,
    )
    event = Event(2, 5, 300, 0.99, 27)
    result = metrics([(row, [event])], Policy(), delays=[500])
    assert result["delays"][500]["fully_masked"] == 2
    assert result["delays"][500]["matched_full"] == 1
    assert result["delays"][500]["excess_ms"] == 140


def test_streaming_level_compensation_never_uses_later_blocks():
    from matchbox.level import Level, offline

    x = np.random.default_rng(86).normal(0, 0.0035, 83 * 320 + 19).astype(np.float32)
    x[2000:8000] *= 25
    x[10000:14000] = 0
    stage = Level()
    blocks = np.pad(x, (0, (-len(x)) % 320)).reshape(-1, 320)
    online = np.concatenate([stage.push(block) for block in blocks])
    np.testing.assert_allclose(online[: len(x)], offline(x), atol=1e-6)
    assert len(stage.energies) == 30


def test_selection_prioritizes_conversation_only_within_validation_resolution():
    from matchbox.selection import choose

    def choice(name, score, false_rate, count, t=0.9):
        return dict(
            model=name,
            views=6,
            right=24,
            score=score,
            false_per_hour=false_rate,
            policy=dict(threshold=t, hits=5),
            sets={
                "cv-adapt": dict(targets=24),
                "interviews": dict(full=count),
                "kokoro": {},
                "libri": {},
            },
        )

    result = choose(
        [
            choice("a", 0.40, 5.0, 1),
            choice("b", 0.39, 5.0, 2),
            choice("c", 0.37, 4.0, 6),
            choice("b", 0.25, 0.6, 1, 0.99),
            choice("d", 0.9, 7.0, 48),
        ]
    )
    assert result["preview"]["model"] == "b"
    assert result["quiet"]["model"] == "b"
    assert result["highest_blended"]["model"] == "a"
    assert result["quiet"]["policy"]["threshold"] == 0.99


def test_qwen_prompt_and_speaker_separation():
    if not (ROOT / "voice-training").exists():
        pytest.skip("Optional voice corpus not installed")
    a = list(records(ROOT / "voice-training", "train"))
    b = list(records(ROOT / "expressive", "test"))
    assert a and b
    for k in ["text", "speaker"]:
        assert not {r[k] for r in a} & {r[k] for r in b}


def test_mining_rejects_uncertain_regions_and_related_words():
    from matchbox.mine import blocked_intervals, candidates

    rows = [
        {"StTime": 2, "EnTime": 3, "Content": "inaudible speech"},
        {"StTime": 6, "EnTime": 7, "Content": "damned"},
        {"StTime": 10, "EnTime": 11, "Content": "She took a seat."},
    ]
    blocked = blocked_intervals(rows)
    assert blocked == [(2, 3), (6, 7)]
    confidence = np.zeros((1350, 6), dtype=np.float32)
    for index in (245, 645, 1045):
        confidence[index : index + 10, 2] = 0.93
    found = candidates(confidence, blocked, 17)
    assert len(found) == 1
    assert found[0][0] < 10.5 < found[0][1]


def test_mining_only_uses_clean_atlanta_training_audio():
    from matchbox.mine import atl_transcripts, blocked_intervals

    folder = ROOT / "mined"
    if not (folder / "counts.json").exists():
        pytest.skip("optional hard-negative experiment is absent")
    exclusions = {key: blocked_intervals(rows) for key, rows in atl_transcripts()}
    assert not list(records(folder, "dev")) and not list(records(folder, "test"))
    clips = list(records(folder, "train"))
    assert clips
    for row in clips:
        assert row["source"] == "CORAAL/ATL" and not row["events"]
        assert row["seconds"] == 2.4
        start = row["offset"]
        assert all(
            a >= start + 2.4 + 0.45 or b <= start - 0.45 for a, b in exclusions[row["recording"]]
        )
