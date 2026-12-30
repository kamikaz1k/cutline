import json

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from matchbox.data import records, read
from matchbox.reviewed import prepare, boundaries
from scripts.verify_calls import downmix, score


def manifests(tmp_path):
    rng = np.random.default_rng(45)
    for name in ("a.wav", "b.wav"):
        sf.write(tmp_path / name, rng.normal(0, 0.03, (48000, 2)), 48000, subtype="PCM_16")
    return [
        dict(
            audio="a.wav", recording="conversation one", speakers=["A", "B"], split="train", events=[]
        ),
        dict(
            audio="b.wav",
            recording="another conversation",
            speakers=["C"],
            split="test",
            events=[dict(word="damn", start=0.38, end=0.73)],
        ),
    ]


def run(tmp_path, items):
    file = tmp_path / "source.jsonl"
    file.write_text("".join(json.dumps(x) + "\n" for x in items))
    return prepare(file, tmp_path / "batch")


def test_valid_batch(tmp_path):
    items = manifests(tmp_path)
    result = run(tmp_path, items)
    assert result["test"]["targets"] == 1 and result["train"]["clean_clips"] == 1
    (row,) = records(tmp_path / "batch", "test")
    assert row["events"] == items[1]["events"] and len(read(row["path"])) == 16000
    assert row["speaker"] != "C" and row["recording"] != "another conversation"
    with pytest.raises(FileExistsError):
        run(tmp_path, items)


@pytest.mark.parametrize(
    "override,error",
    [
        ({"speakers": ["c", "b"]}, "Speaker"),
        ({"recording": "CONVERSATION one"}, "Recording"),
        ({"audio": "a.wav"}, "Duplicate"),
        ({"events": None}, "events"),
        ({"audio": "../other.wav"}, "directory"),
        ({"events": [dict(word="damn", start=0.9, end=1.1)]}, "Word times"),
        ({"events": [dict(word="chair", start=0.3, end=0.4)]}, "Unsupported"),
    ],
)
def test_reject_bad_manifest_without_partial_dataset(tmp_path, override, error):
    items = manifests(tmp_path)
    items[1].update(override)
    with pytest.raises(ValueError, match=error):
        run(tmp_path, items)
    assert not (tmp_path / "batch").exists()


def test_nonoverlapping_intervals():
    with pytest.raises(ValueError):
        boundaries(
            [dict(word="damn", start=0.31, end=0.61), dict(word="damn", start=0.51, end=0.91)], 16000
        )
    with pytest.raises(ValueError):
        boundaries(
            [dict(word="damn", start=0.2, end=0.603), dict(word="damn", start=0.602, end=0.9)], 16000
        )


def test_clean_reviewed_recording_without_false_alarms():
    from matchbox.benchmark import evaluate_set
    from matchbox.stream import Policy

    row = dict(recording="clean", events=[], seconds=12)
    result, cases = evaluate_set([(row, [])], Policy())
    assert not cases
    assert result["recordings"]["clean"]["matched_full"] == 0
    assert result["recordings"]["clean"]["false_masks"] == 0
    assert result["delays"][500]["false_per_hour"] == 0


def test_call_end_to_end_coverage():
    source = np.ones(1000 * 16 + 13, dtype="float32")
    output = source.copy()
    output[10 * 16 : 30 * 16] = 0
    output[300 * 16 : 500 * 16] = 0
    output[-2:] = 0
    clips = [dict(start=0.010, end=0.030), dict(start=0.230, end=0.310), dict(start=0.6, end=0.9)]
    stats = score(source, output, clips)
    assert stats["full"] == stats["partial"] == 1 and stats["masks"] == 3
    assert stats["changed_word_ms"] == 30 and stats["false_masks"] == 0
    assert score(source, output, [])["false_masks"] == 3
    with pytest.raises(ValueError):
        score(source, output[:-1], [])


def test_continuous_downmix(tmp_path):
    x = np.random.default_rng(182).normal(0, 0.07, (48000 * 23 + 239, 2)).astype("float32")
    path = tmp_path / "stereo.wav"
    sf.write(path, x, 48000, subtype="FLOAT")
    np.testing.assert_allclose(downmix(path), resample_poly(x.mean(1), 16000, 48000), atol=1e-6)
