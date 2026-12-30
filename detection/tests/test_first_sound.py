from types import SimpleNamespace

import numpy as np
import pytest

from detection.first_sound import aggregate, cut, status, tally
from detection.mask500 import Window
from detection.phone_alignment import agrees, align, isolate


def test_every_500_ms_interval_matches_the_frozen_policy():
    window = Window(500, 240)
    for t in (20, 100, 580, 660, 980, 1220):
        for wait in (0, 0.5, 9.9, 10.1, 20, 40, 101, 300, 800):
            for n in (320, 15999, 19200):
                assert cut(window, 500, t, wait, n) == window.interval(t, wait, n)
    # At 250 ms a decision at 340 + 10 with 20 ms margin can start at 120 ms.
    assert cut(window, 250, 340, 10, 16000) == (120 * 16, 580 * 16)
    assert cut(window, 250, 340, 10.01, 16000) == (140 * 16, 580 * 16)
    assert cut(window, 99, 340, 10, 16000) == (280 * 16, 580 * 16)
    assert cut(window, 100, 340, 10, 16000) == (280 * 16, 580 * 16)
    assert cut(window, 99, None, 0, 16000) is None
    with pytest.raises(ValueError):
        cut(window, 99, 340, float("nan"), 16000)


def test_everything_after_the_first_sound_has_to_be_hidden():
    span = (500, 800)
    start, end = 630 * 16, 800 * 16
    assert status(span, 630, (0, end)) == "full"
    assert status(span, 630, (start, end)) == "first_only"
    assert status(span, 630, (start + 1, end)) == "beyond_first"
    assert status(span, 630, (start, end - 1)) == "ending_exposed"
    assert status(span, 630, (0, end - 1)) == "ending_exposed"
    assert status(span, 630, (end, end + 10)) == "miss"
    assert status(span, 630, None) == "miss"
    assert status(span, None, (start, end)) == "unknown"
    assert status(span, None, (0, end)) == "full"
    assert tally(span, 630, (start, end), 800, 250)["minus40"] == 0
    with pytest.raises(ValueError):
        status(span, 800, None)
    with pytest.raises(ValueError):
        tally(span, 630, (start, end), 990, 250)


def test_same_decisions_same_denominator_missing_phone_and_no_borrowed_edit():
    row = dict(
        id="a",
        labels=[1, 1, 2, 3],
        times=[[0, 320], [480, 720], [960, 1120], [1520, 1680]],
        samples=32000,
    )
    links = {
        "a": [(120, [0, 130, 320]), (None, None), (30 + 960, None), (1550, [1520, 1550, 1680])]
    }
    events = {"a": [[1, 340], [1, 820], [2, 980], [2, 1620]]}
    costs = {"a": {t: 10 for c, t in events["a"]}}
    r = aggregate([row], links, events, costs, Window(500, 240))
    assert r[250]["all"]["targets"] == 4
    assert r[250]["all"]["aligned"] == 3
    assert r[250]["all"]["full"] == 1
    assert r[250]["all"]["accepted"] == 2
    assert r[250]["initial_f"]["first_only"] == 1
    assert r[250]["initial_f"]["unknown"] == 1
    assert r[250]["all"]["miss"] == 1
    assert r[250]["consistent"]["targets"] == 2
    assert r[500]["all"]["full"] == 3
    assert r[500]["all"]["accepted"] == 3
    assert r[99]["all"]["accepted"] == 1


def test_alignment_stays_inside_word_and_uses_the_second_phone_boundary():
    word = SimpleNamespace(name="fuck", start=8, duration=28)
    phones = [
        SimpleNamespace(name="F", start=8, duration=11),
        SimpleNamespace(name="AH", start=19, duration=8),
    ]

    class Segment:
        def __init__(self):
            self.name, self.start, self.duration = word.name, word.start, word.duration

        def __iter__(self):
            return iter(phones)

    class Decoder:
        def __init__(self):
            self.passes = 0

        def lookup_word(self, w):
            return w == word.name

        def set_align_text(self, text):
            assert text == word.name

        def set_alignment(self):
            assert self.passes == 1

        def start_utt(self):
            pass

        def process_raw(self, raw, full_utt):
            self.passes += 1
            assert len(raw) == (320 + 160) * 32 and full_utt

        def end_utt(self):
            pass

        def get_alignment(self):
            return [Segment()]

    pcm = np.zeros(16000, dtype="<i2")
    d = Decoder()
    assert align(d, pcm, ["unknown"], 80) == (None, "unknown")
    assert isolate(d, pcm[:-1], word.name, 680, 1000) == (None, "outside_clip")
    assert isolate(d, pcm, word.name, 400, 720) == (510, "usable")
    assert d.passes == 2
    assert agrees((400, 720), 510, (410, 550, 700))
    assert not agrees((400, 720), 510, (410, 560, 700))
    assert not agrees((400, 720), 510, (200, 510, 700))
    assert not agrees((400, 720), None, (410, 510, 700))
    phones[0].name = "SH"
    assert isolate(Decoder(), pcm, word.name, 400, 720) == (None, "pronunciation")
