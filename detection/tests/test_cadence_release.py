"""Synthetic checks for the public metric, listening examples and release boundary."""

import json
import math

import numpy as np
import pytest

from detection.cadence.continuity import stalls
from detection.cadence.examples import LENGTH, clip_edits
from detection.cadence.metric import Alert, Word, cut_start, queued_waits, score
from detection.cadence.provenance import tags
from detection.cadence.reader import render
from detection.cadence.release import DRAFT, space_card, validate_csv, vet
from detection.cadence.score import queued
from detection.cadence.story import check_public, inline


def test_space_card_links_remain_relative_to_the_published_files():
    assert space_card() == (DRAFT / "space" / "README.md").read_text()


def test_worked_example_holds_back_first_vowel():
    word = Word("A", 0, 320, 130)
    event = Alert("A", 200, 8, 440)
    assert cut_start(event, 100) == 130
    assert cut_start(event, 100, 20) == 140
    assert cut_start(Alert("A", 260, 0, 500), 100) == 180
    hit = score([word], [event], 100)
    assert hit["words"] == [
        {"matched": True, "whole": False, "on_time": True, "fully_audible": False}
    ]
    assert not score([word], [event], 100, 20)["words"][0]["on_time"]
    assert not score([Word("A", 0, 320)], [event], 100)["words"][0]["on_time"]


def test_first_alert_consumes_a_word_and_incidental_credit_is_excluded():
    words = [Word("A", 0, 170, 45), Word("A", 180, 385, 290), Word("B", 510, 810, 600)]
    decisions = [
        Alert("A", 20, 2, 160),
        Alert("A", 50, 1, 600),
        Alert("A", 270, 6, 440),
        Alert("C", 520, 7, 820),
        Alert("B", 1811, 1, 2010),
    ]
    out = score(words, decisions[::-1], 100)
    assert out["unmatched_alerts"] == 3
    assert [x["on_time"] for x in out["words"]] == [False, True, False]
    assert [x["matched"] for x in out["words"]] == [True, True, False]
    assert not any(x["fully_audible"] for x in out["words"])
    assert score([], decisions, 250)["unmatched_alerts"] == 5


def test_scorer_counts_end_touches_and_exact_cut_start():
    w = Word("A", 120, 400, 190)
    assert score([w], [Alert("A", 120, 6, 400)], 250)["words"][0]["whole"]
    assert score([w], [Alert("B", 120, 6, 120)], 250)["words"][0]["fully_audible"]
    assert score([w], [Alert("A", 1400, 1, 1640)], 250)["words"][0]["matched"]
    assert not score([w], [Alert("A", 1401, 1, 1640)], 250)["words"][0]["matched"]
    assert score([w], [Alert("A", 400, 20, 580)], 250)["words"][0]["on_time"]
    assert not score([w], [Alert("A", 400, 20.001, 580)], 250)["words"][0]["on_time"]


def test_standalone_wait_and_burst_reproduce_vector_result():
    s = np.array([8, 44, 12, 8, 8, 6, 40, 2, 8, 25])
    actual = queued(s, [len(s)])
    np.testing.assert_allclose(actual, list(queued_waits(s)))
    r = stalls(s, actual)
    assert r[20] == {"wait": 6, "compute": 3, "runs": 3, "longest": 3}
    assert r[250] == {"wait": 0, "compute": 0, "runs": 0, "longest": 0}


def test_invalid_metric_inputs_raise():
    for x in [-0.01, math.inf, math.nan]:
        with pytest.raises(ValueError):
            list(queued_waits([x]))
        with pytest.raises(ValueError):
            cut_start(Alert("A", 100, x, 300), 250)
    with pytest.raises(ValueError):
        score([Word("A", 200, 240, 240)], [], 250)
    with pytest.raises(ValueError):
        score([Word("A", 200, 240), Word("A", 10, 15)], [], 250)
    with pytest.raises(ValueError):
        list(queued_waits([7], hop=0))


def test_crop_uses_samples_and_never_moves_a_cut_earlier():
    assert clip_edits([[0, 35], [75, 250], [428.5, 480], [2080, 2200]], 1600) == [
        [0, 2400],
        [5256, 6080],
        [31680, LENGTH],
    ]


@pytest.mark.parametrize(
    "secret",
    [
        "data-cutline-private",
        "new AudioContext",
        "atob('a')",
        "<iframe src=",
        "http://127.0.0.1:10/",
        "token_secret",
        "data:audio",
        "examples.wav",
        "/Users/anyone",
        "100.73.14.9",
        ".".join(("device", "example", "ts", "net")),
        "modal.com/apps/sample",
        "/home/anyone",
        "artifacts/scores",
        "a" * 64,
        'id="listen"',
    ],
)
def test_public_text_rejects_private_markers(secret):
    with pytest.raises(ValueError):
        check_public("Research notes " + secret)


def test_inline_json_cannot_terminate_script():
    value = ["</script><h1>text", "å"]
    encoded = inline(value)
    assert "<" not in encoded and json.loads(encoded) == value


def test_reader_escapes_draft_text_and_retains_accessible_tables():
    text = render(
        "# Sound\n\n**A** <script> and [source](https://example.com/)\n\n"
        "## Data\n\n| Delay | Count |\n| --- | ---: |\n| 100 ms | 10 |"
    )
    assert "<strong>A</strong> &lt;script&gt; and source" in text
    assert "https:" not in text and "<script>" not in text
    assert '<th scope="row">100 ms</th><td>10</td>' in text
    assert '<th scope="col">Count</th>' in text
    for invalid in ["@@STRESS@@", "|A|B|\n|---|---|\n|1|", "|A|B|\n|---|foo|\n|1|2|"]:
        with pytest.raises(ValueError):
            render("# Study\n\n" + invalid)


def test_public_release_has_explicit_members_and_tabular_limits():
    with pytest.raises(ValueError):
        vet({"space/README.md": "ok", "other": "not in package"})
    row = "role,targets,on_time\nprior,938,500\n"
    assert validate_csv(row, 1)[0]["on_time"] == "500"
    with pytest.raises(ValueError):
        validate_csv(row.replace("prior", "=formula()"), 1)
    with pytest.raises(AssertionError):
        validate_csv(row.replace("role", "speaker"), 1)


def test_license_tag_reader_rejects_duplicate_recordings(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("file, license\nexample, CC-by\n")
    assert tags(path) == {"example": "cc-by"}
    path.write_text(path.read_text() + "example, cc-by\n")
    with pytest.raises(ValueError):
        tags(path)
