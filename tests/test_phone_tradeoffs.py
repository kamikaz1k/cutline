"""Chart denominators, labels and locked decisions must agree with the replay."""

import copy
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from scripts import listening_burden, listening_groups
from scripts import phone_tradeoffs as trade
from scripts.export_choices import pack


@pytest.fixture
def evidence():
    path = Path("artifacts/detection/student/phone.json")
    if not path.is_file():
        pytest.skip("Saved app comparison required")
    return json.loads(path.read_text())


def test_known_counts_and_separate_samples(evidence):
    listening_burden.attach(Path("artifacts/detection/student"), evidence)
    models = trade.rows(evidence)
    public = pack(evidence)
    scored = [
        (r.hits, r.extra, round(r.rate, 2)) for r in models if r.method != "student"
    ]
    assert scored == [
        (755, 56, 6.28),
        (702, 30, 3.36),
        (663, 43, 4.82),
        (547, 56, 6.28),
        (610, 34, 3.81),
        (22, 56, 6.28),
        (173, 20, 2.24),
    ]
    text = trade.priorities(evidence, models)
    for s in (
        "53 more",
        "26 fewer",
        "both covered 648",
        "only Tuned covered 54",
        "neither covered 129",
        "95% interval 1.2 to 9.6",
        "95% interval 1.17 to 6.47",
        "5.10 s/h",
        "3.12 s/h",
        "54 cuts",
        "40.68 seconds",
        "22.80 seconds",
        "41 of those gaps",
        "17 new ones",
        "11 of 16 conversations",
    ):
        assert s in text
    for r in models:
        original = public["cells"][f"old-{r.ms}-app"][r.method]
        long = public["cells"][f"long-{r.ms}-app"][r.method]
        assert r.hits == original["good"] and r.n == original["n"] == 938
        assert round(r.rate, 2) == round(long["extra"] / long["hours"], 2)
        assert long["extra"] == r.extra
        assert all(
            f"{x}" in text
            for x in (r.hits, r.extra, f"{r.coverage:.1f}%", f"{r.rate:.2f}")
        )
    for tag, counts in (
        ("long", [41, 17]),
        ("ordinary", [9, 8]),
        ("confusable", [10, 2]),
    ):
        source = public["cells"][f"{tag}-500-app"]
        assert [source[k]["uniqueCuts"] for k in ("staged", "rapid")] == counts


def test_play_through_requires_no_shared_samples_with_any_other_cut():
    a = {
        "id": 5,
        "shift": 0,
        "group": 1,
        "samples": 1500,
        "words": [{"a": 25, "b": 26}],
    }
    left = [{**a, "cuts": [[10, 20], [30, 40], [50, 60]]}]
    right = [{**a, "cuts": [[20, 35], [39, 49]]}]
    # The first gap touches an edge. The middle gap overlaps both the mute of the
    # marked word and another edit. It does not count twice. The last is clear.
    assert listening_burden.exclusive(left, right) == {
        "unique": 2,
        "fewer": 0,
        "ties": 0,
        "clips": 1,
    }
    assert listening_burden.exclusive(right, left)["unique"] == 0
    with pytest.raises(ValueError, match="offsets"):
        listening_burden.exclusive(left, [{**right[0], "shift": 20}])
    with pytest.raises(ValueError, match="reference"):
        listening_burden.exclusive(left, [{**right[0], "words": []}])


def test_speaker_pairs_combine_the_same_people_across_recordings(evidence):
    from scripts.export_phone_report import partners

    listening_burden.attach(Path("artifacts/detection/student"), evidence)
    rows = evidence["conversationPairs"]
    assert [r["n"] for r in rows] == [1, 6, 2, 13]
    assert [r["rapid"]["extra"] for r in rows] == [3, 7, 10, 10]
    assert all("group" not in r and "id" not in r for r in rows)
    if "student" in rows[0]:
        assert [r["student"]["extra"] for r in rows] == [1, 11, 6, 8]
        assert [r["student"]["accepted"] for r in rows] == [1, 4, 1, 7]
        assert "1.91-hour pair" in partners(evidence)
        assert "-0.86 to +2.04" in partners(evidence)
    else:
        assert not partners(evidence)
    assert "conversationPairs" not in pack(evidence)
    with pytest.raises(ValueError, match="Unpaired conversation"):
        listening_burden.speaker_pairs(
            {
                "rapid": [
                    {
                        "group": 1,
                        "id": 4,
                        "samples": 1,
                        "shift": 0,
                        "words": [],
                        "extra": [],
                    }
                ],
                "staged": [
                    {
                        "group": 2,
                        "id": 4,
                        "samples": 1,
                        "shift": 0,
                        "words": [],
                        "extra": [],
                    }
                ],
            },
            {},
        )


def test_speaker_counts_reconcile_before_reweighting(evidence):
    base = Path("artifacts/detection/student")
    row = listening_groups.comparison(base, evidence, 500, "staged", "rapid")
    assert row["large"] == [573, 452, 419] and row["rest"] == [365, 303, 283]
    assert [row[k] for k in ("wins", "losses", "tied", "small")] == [10, 6, 18, 15]
    assert row["weighted"] == pytest.approx(100 * 53 / 938)
    assert row["equal"] == pytest.approx(-0.15506, abs=1e-5)
    evidence["paired"]["old-500-app"]["staged-rapid"]["onTimePP"]["balanced"] = 0
    with pytest.raises(ValueError, match="paired"):
        listening_groups.comparison(base, evidence, 500, "staged", "rapid")


def test_merged_gaps_exclude_partial_overlaps_and_keep_touching_edges():
    clip = {
        "words": [{"a": 20, "b": 30}],
        "cuts": [[10, 20], [21, 29], [30, 45]],
        "removed": 33,
    }
    assert listening_burden.unrelated([clip], {"edits": 3, "outsideMS": 25}) == {
        "cuts": 2,
        "durationMS": 25,
    }
    clip["cuts"][0][1] = 22
    with pytest.raises(ValueError, match="unmerged"):
        listening_burden.unrelated([clip], {"edits": 3, "outsideMS": 25})


def test_svg_uses_zero_based_independent_scales(evidence):
    result = trade.rows(evidence)
    tree = ElementTree.fromstring(trade.svg(result))
    bars = tree.findall(".//{*}rect")
    green = [float(x.attrib["width"]) for x in bars if x.get("fill") == trade.GREEN]
    orange = [float(x.attrib["width"]) for x in bars if x.get("fill") == trade.RUST]
    scale = max(12, trade.math.ceil(max(v.rate for v in result)))
    assert green == pytest.approx([217 * r.hits / r.n for r in result], abs=0.006)
    assert orange == pytest.approx([217 * r.rate / scale for r in result], abs=0.006)
    assert tree.get("role") == "img"
    assert tree.find("{*}desc").text.count("separate conversations") == len(result)
    assert not tree.findall(".//{*}script")
    assert int(tree.get("height")) > max(
        float(t.get("y")) for t in tree.findall(".//{*}text")
    )


def test_fails_closed_on_stale_or_inconsistent_totals(evidence, tmp_path):
    marker = trade.START + "\n" + trade.END
    doc = tmp_path / "demo.md"
    out = trade.update(doc, evidence, marker, False)
    assert trade.update(doc, evidence, out, True) == out
    (tmp_path / trade.CHART).write_text("old")
    with pytest.raises(ValueError, match="Regenerate"):
        trade.update(doc, evidence, out, True)
    evidence["cells"]["long-500-app"]["rapid"]["stats"]["hours"] += 0.01
    with pytest.raises(ValueError, match="same word"):
        trade.rows(evidence)


def test_paired_disagreement_is_not_silently_overlooked(evidence):
    evidence["paired"]["old-500-app"]["staged-rapid"]["gains"] += 1
    with pytest.raises(ValueError, match="Paired wins"):
        trade.priorities(evidence, trade.rows(evidence))


def test_only_fully_replayed_candidates_and_mark_both_alert_limits(evidence):
    # Stand-in rows for rendering tests only. No synthetic data leave this process.
    for tag in ("old", "long", "ordinary", "confusable"):
        for ms in (100, 250, 500):
            sample = evidence["cells"][f"{tag}-{ms}-app"]
            sample["student"] = copy.deepcopy(sample["rapid"])
    for ms, key in [(100, "ordinary"), (500, "confusable")]:
        item = evidence["cells"][f"old-{ms}-app"]["student"]
        item["raw"][key] = 100
        item["within"] = False
    values = trade.rows(evidence)
    assert [(r.ms, r.label) for r in values if r.method == "student"] == [
        (500, "Over alert limit"),
        (250, "Compact finalist"),
        (100, "Over alert limit"),
    ]
    assert len(values) == 10
    assert [
        r.ms for r in values if r.method == "staged" and r.label == "Over alert limit"
    ] == [250, 100]
    assert "Over alert limit" in trade.svg(values)
    del evidence["cells"]["long-500-app"]["student"]
    with pytest.raises(ValueError, match="Finish all three"):
        trade.rows(evidence)


def test_rejects_wrong_eligibility_or_wrong_duration_units(evidence):
    underlying = evidence["cells"]["old-250-app"]["rapid"]
    underlying["within"] = False
    with pytest.raises(ValueError, match="disagree"):
        trade.rows(evidence)
    underlying["within"] = True
    evidence["cells"]["ordinary-500-app"]["staged"]["stats"]["outsideMS"] /= 1000
    with pytest.raises(ValueError, match="units"):
        trade.priorities(evidence, trade.rows(evidence))
