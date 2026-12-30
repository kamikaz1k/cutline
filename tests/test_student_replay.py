"""Target scoring invariants on toy timelines, plus locked local receipts if present."""

from pathlib import Path

import pytest

if not Path("artifacts/podcasts/paired/NemoRapid.json").exists():
    pytest.skip("Local build 6 exports required", allow_module_level=True)

from detection.student.editor_check import validate_player
from detection.student.fresh_score import FRESH, grade, span, stability
from detection.student.report import prefix_check
from detection.student.shared import ROOT, digest, read


def example(
    signals, words=None, shift=0, model="staged", ms=250, mode="app", duration=1000
):
    if words is None:
        words = [(1, 380, 410, 680)]
    truth = [
        dict(word="x", label=c, times=[a, b], first=p, agrees=True)
        for c, a, p, b in words
    ]
    r = dict(
        id="clip",
        samples=16 * duration,
        group="g",
        events=truth,
        raw_count=len(truth),
        agrees=True,
    )
    key = model if model == "staged" else str(ms)
    output = dict(
        id="clip",
        samples=16 * (duration + shift),
        shift=shift,
        activeSeconds=0,
        packets=0,
        events={key: [dict(time=t, label=c, active=[]) for c, t in signals]},
    )
    return grade(r, output, model, ms, mode)


def test_first_sound_boundary_is_inclusive_and_uses_correct_class():
    # Original fires at 660 and can begin at 410. Tuned reserves another 20 ms.
    hit = example([(1, 660)])
    assert hit["cuts"] == [[410, 900]]
    w = hit["words"][0]
    assert (w["accepted"], w["full"], w["open"], w["pastMS"]) == (1, 0, 0, 0)
    assert example([(1, 660)], model="rapid")["cuts"] == [[430, 900]]
    for model in ("staged", "rapid"):
        assert example([(1, 660)], model=model, mode="common")["cuts"] == [[440, 900]]
        assert example([(1, 660)], model=model, mode="slow")["cuts"] == [[450, 900]]
    assert example([(1, 660)], [(1, 380, None, 680)])["words"][0]["accepted"] == 0
    assert example([(1, 660)], [(1, 380, 409, 680)])["words"][0]["accepted"] == 0
    assert example([(1, 660)], [(1, 380, 410, 901)])["words"][0]["accepted"] == 0
    wrong = example([(2, 660)])
    assert wrong["words"][0]["accepted"] == 0
    assert wrong["words"][0]["open"] == 0 and len(wrong["extra"]) == 1


def test_prefix_check_only_tightens_the_matched_deadline():
    accepted = [
        example([(1, 660)], [(1, 410 - prefix, 531, 600)])
        for prefix in (0, 60, 61, 100, 101)
    ]
    missed = [
        example([(2, 660)]),
        example([]),
        example([(1, 660)], [(1, 380, 409, 680)]),
    ]
    result = prefix_check(accepted + missed, "staged", 250, "app")
    assert result == dict(whole=1, cap60=2, cap100=4, primary=5, halfway=0)
    long_opening = example([(1, 660)], [(1, 300, 412, 516)])
    assert prefix_check([long_opening], "staged", 250, "app")["halfway"] == 1
    common = example([(1, 660)], [(1, 370, 472, 700)], mode="common")
    assert prefix_check([common], "staged", 250, "common")["cap60"] == 0


def test_padding_only_alert_is_skipped_and_overlapping_alerts_are_counted_separately():
    assert example([(1, 1300)], [])["alerts"] == 0
    cuts = example([(1, 340), (2, 420)], [])
    assert cuts["alerts"] == len(cuts["extra"]) == 2
    assert cuts["cuts"] == [[90, 660]]
    assert cuts["outside"] == 570
    intervals = [(1, 300, 350, 450), (1, 460, 500, 640)]
    repeated = example([(1, 500)], intervals, ms=500)
    assert sum(t["accepted"] for t in repeated["words"]) == 1
    assert sum(t["open"] for t in repeated["words"]) == 0


def test_phase_robustness_counts_one_source_once():
    cases = [[example([(1, 660)], shift=shift)] for shift in (0, 20, 40, 60)]
    assert stability(cases) == dict(always=1, sometimes=0, never=0, offsets=[1] * 4)
    cases[1] = [example([], shift=20)]
    assert stability(cases) == dict(
        always=0, sometimes=1, never=0, offsets=[1, 0, 1, 1]
    )


def test_adaptive_extension_cannot_reopen_expired_audio():
    event = dict(time=500, active=[0.0] * 16 + [1.0])
    rule = dict(threshold=0.5, padding=200)
    assert span(event, 100, rule, "app", False, 1600, 20) == (420, 740)
    assert span(event, 500, rule, "app", False, 1600, 20) == (20, 1040)


def test_frozen_files_are_unchanged():
    path = ROOT / "preflight.json"
    if not path.exists():
        pytest.skip("Optional preflight receipt")
    for name, checksum in read(path).items():
        assert digest(Path(name)) == checksum, name


def test_installed_swift_edits_match_when_local_trace_available():
    if not (FRESH / "player-masks.json").is_file():
        pytest.skip("Optional Swift replay")
    assert validate_player()["verified"] == 114
