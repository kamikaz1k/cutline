"""Offline checks for phone timing, paired comparisons and numeric-only exports."""

import io
import json
from copy import deepcopy

import numpy as np
import pytest

from detection.student.context import start_at
from detection.student.history import crop
from detection.student.independent import aligned, windows
from detection.student.interruptions import classify
from detection.student.pack import verify_fields
from detection.student.report import compare, summarize
from scripts.export_choices import END, START, pack, render


def test_group_resampling_keeps_pairs_together():
    assert summarize([(0, 0)]) is None
    single = summarize([(3, 30), (0, 0)])
    assert single == {"contributing": 1, "delta": 0.1, "balanced": 0.1}
    # Weighting by examples gives +8/10. Giving each speaker equal weight gives zero.
    agg = summarize([(9, 9), (-1, 1)], count=3000)
    assert agg["delta"] == 0.8 and agg["balanced"] == 0
    assert agg["interval"] == [-1, 1] and agg["leaveOneOut"] == [-1, 1]
    assert agg == summarize([(9, 9), (-1, 1)], count=3000)
    exposed = summarize([(1, 1), (2, 2), (0, 0)], count=3000)
    assert 0 < exposed["defined"] < 3000 and exposed["interval"] == [1, 1]


def test_paired_metric_rejects_changed_truth():
    word = dict(
        id="a",
        index=0,
        word="word",
        a=0,
        b=250,
        p=100,
        agrees=True,
        accepted=1,
        full=0,
        open=0,
    )
    rec = dict(
        id="a",
        samples=16000,
        shift=0,
        group="z",
        extra=[],
        cuts=[[50, 250]],
        outside=0,
        words=[word],
    )
    other = deepcopy(rec)
    other["words"][0].update(accepted=0, open=1)
    s = compare([rec], [other])
    assert s["gains"] == 1 and s["losses"] == 0 and s["onTimePP"]["delta"] == 100
    assert s["audiblePP"]["delta"] == -100
    no_targets = dict(
        rec, id="b", group="second", words=[], extra=[[2, 100]], samples=16000 * 3599
    )
    stream = compare([rec, no_targets], [other, dict(no_targets, extra=[])], rates=True)
    assert stream["onTimePP"]["delta"] == 100
    assert stream["onTimePP"]["contributing"] == 1
    assert stream["extraPH"]["contributing"] == 2
    assert stream["extraPH"]["delta"] == 1
    for field in ("p", "a", "b", "index"):
        modified = deepcopy(other)
        modified["words"][0][field] += 1
        with pytest.raises(AssertionError):
            compare([rec], [modified])


def test_source_matched_controls_do_not_cancel_false_alarms_across_sets():
    x = dict(
        id="a",
        samples=16000 * 3600,
        shift=0,
        group="g",
        words=[],
        extra=[[1, 100], [2, 120]],
        cuts=[[0, 360]],
        outside=360,
    )
    y = dict(x, extra=[], cuts=[], outside=0)
    delta = compare([x], [y], controls=True)
    assert delta["extraPH"]["delta"] == 2 and delta["cutsPH"]["delta"] == 1
    assert delta["outsideSecH"]["delta"] == 0.36
    with pytest.raises(AssertionError):
        compare([x], [dict(y, samples=100)], controls=True)


def test_history_check_shares_the_same_audio_and_discards_future_decisions():
    # Original clip is 175 ms long and starts 800 ms into the joined stream.
    # Packet 3 is partial. Nothing after 160 ms belongs in the comparison.
    x = {
        "samples": 16 * 2000,
        "shift": 0,
        "events": {
            "500": [
                {"time": t, "label": 1, "active": list(range(20))}
                for t in (780, 800, 820, 960, 980, 1000)
            ]
        },
    }
    out = crop(x, 800, 175 * 16, "rapid", 500)
    assert out["events"]["500"] == [
        dict(time=20, label=1, active=list(range(7))),
        dict(time=160, label=1, active=[]),
    ]
    assert out["packets"] == 2 and out["shift"] == 0 and out["samples"] == 175 * 16
    x["events"]["500"][2]["active"][7] = 1000
    assert crop(x, 800, 175 * 16, "rapid", 500) == out
    assert crop(x, 800, 79 * 16, "rapid", 500)["events"]["500"] == []
    with pytest.raises(AssertionError):
        crop(x, 820, 175 * 16, "rapid", 500)


def test_context_grid_preserves_phase_and_never_truncates():
    for cursor in (0, 1, 1279, 1280, 21083):
        for gap in (0, 3, 80, 200, 900, 500000):
            result = start_at(cursor, gap)
            assert result % 1280 == 0
            assert (
                cursor + min(gap, 240) * 16
                <= result
                < cursor + min(gap, 240) * 16 + 1280
            )
            assert result - cursor < 320 * 16


def test_fixed_alignment_and_merged_audio_windows():
    line = 'name = "a - words" xmin = 9.000 xmax = 9.25 text = "damn"'
    tiers = 'name = "a - phones" xmin = 9.000 xmax = 9.040 text = "d"'
    (first,) = aligned(line + " " + tiers)
    assert first["first"] == 9040 and first["times"] == [9000, 9250]
    second = dict(first, times=[10960, 11200], first=11010)
    blocks = windows([first, second], 16000, 8000, 2000)
    assert blocks == [[960, 13200, [first, second]]]
    with pytest.raises(AssertionError):
        aligned(line + " " + tiers.replace("9.040", "9.250"))


def test_unmatched_review_does_not_guess_a_target_from_silence():
    assert classify((1000, 1400), []) == "neither"
    assert classify((1000, 1400), [[1200, 1320, "related"]]) == "related"
    assert (
        classify((1000, 1400), [[0, 200, "related"], [1001, 1300, "exact"]]) == "exact"
    )
    assert (
        classify((1000, 1400), [[0, 879, "exact"], [1521, 1620, "exact"]]) == "neither"
    )


def test_numeric_training_archive_rejects_extra_payloads_and_missing_values():
    n = np.array([4, 4], np.int32)
    arrays = dict(
        lengths=n,
        rapid=np.zeros((8, 15, 5), np.float16),
        rapid_hint=np.zeros((8, 128), np.int8),
    )

    def verify(data):
        buf = io.BytesIO()
        np.savez(buf, **data)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as archive:
            verify_fields("rapid", archive, n, 1)

    verify(arrays)
    for field in ("transcript", "path", "wav", "speaker", "test", "mask"):
        with pytest.raises(AssertionError):
            verify(dict(arrays, **{field: np.zeros(2)}))
    with pytest.raises(AssertionError):
        verify(dict(arrays, lengths=n[::-1] + 4))
    arrays["rapid"][3, 0, 0] = np.nan
    with pytest.raises(AssertionError):
        verify(arrays)


def test_public_export_is_numeric_and_drops_source_details():
    s = dict(
        n=938,
        accepted=741,
        open=101,
        full=601,
        outsideMS=500,
        extra=3,
        pastMS=100,
        privatePaths=["private-id"],
        transcript="private-id",
    )
    c = dict(stats=s, raw=dict(ordinary=26, confusable=13))
    data = dict(
        cells={"old-500-app": {k: c for k in ("staged", "rapid", "direct")}},
        limits={"500": [741, 26, 13]},
    )
    payload = pack(data)
    text = render("x" + START + "{}" + END + "y", payload)
    assert "private-id" not in text
    assert json.loads(text.split(START)[1].split(END)[0]) == payload
    assert render(text, payload) == text
    with pytest.raises(AssertionError):
        render(text + text, payload)
    s["accepted"] = "js"
    with pytest.raises(AssertionError):
        pack(data)
