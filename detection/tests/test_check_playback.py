from collections import Counter
import json

import numpy as np
import pytest

from detection import check_playback as check, publish
from detection.mask500 import Window


def test_verified_summary_requires_a_matching_edit_and_reports_only_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(publish, "ROOT", tmp_path)
    assert publish.playback_counts() == {}
    masks = tmp_path / "replay/int4/podcasts/mask500.json"
    masks.parent.mkdir(parents=True)
    values = dict(positive_clips=3, targets=4, positive_removed=9280)
    masks.write_text(json.dumps({"policies": {k: values for k in check.MODES}}))
    counts = dict(reference=4, recognized_before=3, still_recognized=0, edited=9280)
    data = dict(
        source=publish.digest(masks),
        clips=3,
        modes={k: counts for k in check.MODES},
    )
    result = tmp_path / "playback-check.json"
    result.write_text(json.dumps(data))
    summary = publish.playback_counts()
    assert summary["playback_blend_still_recognized"] == 0
    assert summary["playback_stagedtext_recognized_before"] == 3
    assert summary["playback_complete"] == 1 and summary["playback_clips"] == 3
    assert all(type(v) is int for v in summary.values())
    timing = tmp_path / "phone-anchors.json"
    timing.write_text("{}")
    subset = dict(reference=2, recognized_before=1, still_recognized=0)
    data.update(phone_anchors=publish.digest(timing), opening_only_stagedtext={"250": subset})
    result.write_text(json.dumps(data))
    assert publish.playback_counts()["opening_250_still_recognized"] == 0
    initial = dict(reference=1, recognized_before=1, still_recognized=0)
    data["opening_only_stagedtext"]["250_f"] = initial
    result.write_text(json.dumps(data))
    check_groups = publish.playback_counts()
    assert check_groups["opening_250_f_recognized_before"] == 1
    assert check_groups["opening_250_other_recognized_before"] == 0
    initial["still_recognized"] = 1
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid first-sound subgroup"):
        publish.playback_counts()
    subset["still_recognized"] = 2
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid first-sound"):
        publish.playback_counts()
    timing.write_text("[]")
    with pytest.raises(ValueError, match="another phone"):
        publish.playback_counts()
    counts["still_recognized"] = 4
    result.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid playback"):
        publish.playback_counts()
    masks.write_text("{}")
    with pytest.raises(ValueError, match="different edit"):
        publish.playback_counts()


def test_offline_progress_has_a_separate_final_checkpoint(monkeypatch):
    snapshots = []
    monkeypatch.setattr(check, "report", lambda **values: snapshots.append(values))
    check.share_progress(0, 881, 0)
    check.share_progress(24, 881, 12)
    check.share_progress(881, 881, 435, finished=True)
    start, first, last = snapshots
    assert (start["phase"], start["batches"], start["eta"]) == (15, 37, 0)
    assert (first["batch"], first["eta"], first["playback_complete"]) == (1, 428.5, 0)
    assert (last["batch"], last["eta"], last["playback_complete"]) == (37, 0, 1)
    with pytest.raises(ValueError):
        check.share_progress(880, 881, 435, finished=True)


def test_saved_timing_reconstructs_only_the_editable_samples():
    x = np.full(27711, 6500, dtype=np.int16)
    y, cuts = check.play(Window(500, 240), x, [[1, 820], [1, 1060]], {820: 9, 1060: 18})
    assert cuts == [(360 * 16, 1300 * 16)]
    a, b = cuts[0]
    np.testing.assert_array_equal(x[:a], y[:a])
    np.testing.assert_array_equal(x[b:], y[b:])
    assert np.max(np.abs(y[a:b])) <= 1800
    assert np.max(np.abs(y[a:b])) > 0
    with pytest.raises(KeyError):
        check.play(Window(500, 240), x, [[1, 820]], {})


def test_opening_probe_only_edits_one_matched_word_and_preserves_every_other_sample():
    x = np.full(18711, 6500, dtype=np.int16)
    w = Window(500, 240)
    row = dict(labels=[1], samples=len(x), times=[[480, 800]])
    events = [[1, 820]]
    costs = {820: 9}
    full, _ = check.play(w, x, events, costs)

    def probe(first):
        return check.opening_edits(row, x, full, events, costs, w, first)

    out = probe(600)
    assert list(out) == ["250"]
    y = out["250"]
    np.testing.assert_array_equal(y[: 600 * 16], x[: 600 * 16])
    assert max(abs(y[600 * 16 : 1060 * 16])) <= 1800
    np.testing.assert_array_equal(y[1060 * 16 :], x[1060 * 16 :])
    assert not probe(None) and not probe(599)
    assert not check.opening_edits(row, x, full, events * 2, costs, w, 600)
    truncated = x[:15007]
    beep, spans = check.play(w, truncated, events, costs)
    np.testing.assert_array_equal(check.alternate_tone(truncated, spans[0], 1060 * 16), beep)
    assert set(check.opening_edits(row, truncated, beep, events, costs, w, 600)) == {"250"}
    with pytest.raises(ValueError, match="Independent tone"):
        check.opening_edits(row, x, x, events, costs, w, 600)


def test_single_mark_classification_and_merged_input_reuse(monkeypatch):
    x = np.full(17500, 6500, dtype=np.int16)
    row = dict(labels=[2], samples=len(x), times=[[400, 560]])
    w = Window(500, 240)
    alerts = [[2, 820]]
    assert check.group(row, alerts, {820: 10}, w) == "full"
    assert check.group(row, alerts, {820: 80}, w) == "partial"
    assert check.group(row, [[1, 820]], {820: 10}, w) == "miss"
    assert check.group(row | dict(times=row["times"] * 2), [], {}, w) == "multiple"
    assert check.single_cut(row, alerts, {820: 80}, w, 430) == "first_only"
    assert check.single_cut(row, alerts, {820: 80}, w, 410) == "beyond_first"
    assert check.single_cut(row, alerts * 2, {820: 80}, w, 420) is None
    assert check.single_cut(row, [[1, 820]], {820: 10}, w, 420) is None
    y, _ = check.play(w, x, alerts, {820: 9})

    def decode(_, inputs):
        assert len(inputs) == 2
        return [Counter({2: 1}), Counter()]

    monkeypatch.setattr(check, "decode", decode)
    part = [(row, x, {"a": (y, 1, "full"), "b": (y.copy(), 1, "full")})]
    assert check.recognize(None, part) == [{"source": Counter({2: 1}), "a": {}, "b": {}}]
