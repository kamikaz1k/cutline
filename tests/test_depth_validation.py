"""Minimal replay examples. The checkpoint and precision controls have independent clocks."""

from pathlib import Path

import numpy as np
import pytest

from detection.depth import cards, precision, validate
from detection.depth.common import ROOT


def test_private_scratch_keeps_canonical_paths():
    before = precision.predict.folder("dev", "d06-e08", 16)
    model = precision.predict.standalone("d06-e08", 16)
    original = precision.OUT
    assert before == ROOT / "w16/dev/d06-e08"
    with pytest.raises(RuntimeError), precision.temporary_scores():
        other = precision.predict.folder("dev", "d06-e08", 16)
        assert before != other and precision.predict.standalone("d06-e08", 16) == model
        assert original == precision.OUT
        raise RuntimeError("Mock interrupt")
    assert (
        not other.exists() and precision.predict.folder("dev", "d06-e08", 16) == before
    )


def test_card_keys_distinguish_zero_and_absent():
    stats = {"n": 764, "accepted": 0, "ordinary": 0, "confusable": 1}
    out = {}
    cards.stamp(out, "v6e8_250", stats, False)
    assert out == {"v6e8_250h": 0, "v6e8_250o": 0, "v6e8_250c": 1}
    with pytest.raises(AssertionError):
        cards.stamp(out, "p250_6_", stats)


def test_sparse_alerts_hold_only_the_correct_class_and_followup():
    scores = np.zeros((80, 15, 5), np.float32)
    scores[:, 5, 1] = np.arange(80)
    reports = validate.encode([[2, 300], [1, 1580]], scores)
    assert reports[0] == {"label": 2, "time": 300, "active": list(range(15, 35))}
    assert reports[1]["active"] == [0]
    second = {"ms": 250, "tier": "strict", "extension": 240}
    item = {"events": {"250-primary": reports[1:], "250-strict": reports[:1]}}
    assert validate.payload(item, second)["events"] == {"250": reports[:1]}


@pytest.mark.skipif(
    not Path("artifacts/podcasts/paired/NemoRapid.json").is_file(),
    reason="Local editor needed",
)
def test_delta_and_phase_pairing():
    from detection.depth.fresh import compare_stream, edited, groups, paired

    row = {
        "id": "a",
        "samples": 16000,
        "group": "sample",
        "raw_count": 1,
        "agrees": True,
        "events": [
            {"label": 2, "word": "x", "times": [50, 450], "first": 80, "agrees": True}
        ],
    }
    cfg = {"ms": 250, "tier": "primary", "extension": 240}

    def values(id="a", shift=0, trigger=300):
        return {
            "id": id,
            "samples": 16000 + 16 * shift,
            "shift": shift,
            "packets": 80,
            "events": {
                "250-primary": [{"label": 2, "time": trigger + shift, "active": []}]
            },
        }

    data = [values(shift=j) for j in (0, 20, 40, 60)]
    pairs = groups([row], data, "held")
    assert all(
        edited(group, cfg, "common")[0]["words"][0]["accepted"] == 1 for group in pairs
    )
    with pytest.raises(ValueError):
        groups([row], [*data, values()], "held")
    with pytest.raises(AssertionError):
        groups([row], [values(id="x")], "held", True)
    live = groups([row], [values(trigger=320)], "held", True)[0]
    base = edited(pairs[0], cfg, "app")
    check = compare_stream(pairs[0], live, base, cfg, "app")
    assert check["changedAlerts"] == check["changedEdits"] == check["changedWords"] == 1
    drift = paired(base, edited(live, cfg, "app"))
    assert drift["lost"] == 1 and drift["added"] == 0
    assert drift["targets"] == {"groups": 1, "passPP": [-100.0, -100.0]}


@pytest.mark.skipif(
    not Path("artifacts/podcasts/paired/NemoRapid.bin").exists(),
    reason="Reference sizes needed",
)
def test_matching_a_leader_does_not_imply_one_working_checkpoint():
    from detection.depth.evaluate import acceptance
    from detection.depth.report import limited, together
    from detection.student.shared import BUDGETS, LIMITS

    eligible = []
    for name, size in [
        ("d06-e08", 100_000_000),
        ("d06-e12", 100_000_000),
        ("d08-e08", 131_000_000),
    ]:
        for ms in BUDGETS:
            n, o, c = LIMITS[ms]
            fail = (name == "d06-e08" and ms == 100) or (
                name == "d06-e12" and ms == 500
            )
            stats = {
                "n": 938,
                "accepted": n - (2 if name == "d08-e08" else 0),
                "ordinary": o,
                "confusable": c + int(fail),
            }
            eligible.append(
                {
                    "tag": name,
                    "bytes": size,
                    "ms": ms,
                    "tier": "primary",
                    "stats": stats,
                    **acceptance(ms, stats),
                }
            )
    assert all(
        limited(eligible, ms)["match"]["tag"].startswith("d06") for ms in BUDGETS
    )
    fixed = together(eligible, "primary")
    assert not any(r["match"] for r in fixed)
    assert [r["tag"] for r in fixed if r["retain"]] == ["d08-e08"]
    assert [r["tag"] for r in fixed if r["within"]] == ["d08-e08"]


@pytest.mark.skipif(
    not Path("artifacts/podcasts/paired/NemoStream.bin").exists(),
    reason="Reference sizes needed",
)
def test_larger_than_original_cannot_be_a_smaller_winner():
    from detection.depth.report import SIZE, limited

    sample = {
        "bytes": SIZE[500] + 1,
        "ms": 500,
        "tag": "x",
        "match": True,
        "within": True,
        "retain": True,
        "stats": {"accepted": 750},
    }
    assert not any(limited([sample], 500).values())


@pytest.mark.skipif(
    not Path("artifacts/podcasts/paired/NemoStream.bin").exists(),
    reason="Reference sizes needed",
)
def test_manifest_check_never_overwrites_a_prior_decision(tmp_path):
    from detection.depth.report import record

    file = tmp_path / "review.json"
    first = {"ms": 500, "hits": 1}
    record(file, first, False)
    digest = file.read_bytes()
    record(file, first, True)
    with pytest.raises(AssertionError):
        record(file, {"ms": 500, "hits": 2}, True)
    assert file.read_bytes() == digest


def test_clip_indicator_does_not_publish_after_exit(monkeypatch, tmp_path):
    updates = []
    monkeypatch.setattr(precision, "publish", lambda **c: updates.append(c))

    class OneRead:
        checks = 0

        def wait(self, interval):
            self.checks += 1
            return self.checks >= 2

        def set(self):
            pass

    class Inline:
        def __init__(self, target, daemon):
            self.cb = target

        def start(self):
            self.cb()

        def join(self):
            return

    monkeypatch.setattr(precision, "Thread", Inline)
    monkeypatch.setattr(precision, "Event", OneRead)
    for k in range(3):
        (tmp_path / f"scores-{k:03}.json").write_text("{}")
    (tmp_path / "scores-003.pending").write_text("{}")
    with precision.clip_progress(tmp_path, 1024):
        pass
    with precision.clip_progress(tmp_path, 619):
        pass
    assert updates == [{"fp_clips": 768}, {"fp_clips": 619}]


def test_profile_includes_flush_cost_and_resets_the_queue():
    from detection.depth.profile import metrics

    # Two slow packets make a 40 ms wait, then the next excerpt starts fresh.
    result = metrics(np.array([30, 30, 5]) * 1_000_000, np.array([2, 1]), 0.05)
    assert result["step"]["n"] == 3 and result["over"] == 2
    assert result["peak_wait"] == 40
    assert result["wait"]["mean"] == 25
    assert result["speed"] == pytest.approx(50 / 65)
    with pytest.raises(AssertionError):
        metrics(np.array([5]), [3], 1)


def test_comparison_traces_first_clock_divergence_and_verifies_original():
    from detection.depth.profile import first_difference

    x = np.zeros((8, 15, 5), dtype=np.float32)
    y = x.copy()
    rule = {
        "mode": "broad",
        "smooth": 0.0,
        "penalty": 0.75,
        "hop": 20,
        "threshold": 4.0,
    }
    x[3, :, 1] = 4.746
    y[3, :, 1] = 4.756
    x[4, :, 1] = y[4, :, 1] = 10
    d = first_difference(x, y, rule, [(2, 100)], [(2, 80)])
    assert d["threshold"] == 4 and d["time"] == 80
    assert d["batch"]["score"] == pytest.approx(3.996)
    assert d["live"]["score"] == pytest.approx(4.006)
    assert not d["batch"]["fired"] and d["live"]["fired"]
    assert d["batch"]["matches_saved"] and d["live"]["matches_saved"]
    changed = first_difference(x, y, rule, [], [(2, 80)])
    assert not changed["batch"]["matches_saved"] and changed["live"]["matches_saved"]


def test_measured_timing_reader_confirms_file_contents_and_set(tmp_path, monkeypatch):
    from detection.depth import times

    fake = tmp_path / "env/bin/python"
    fake.parent.mkdir(parents=True)
    fake.touch()
    monkeypatch.setattr(times, "PYTHON", fake)
    monkeypatch.setattr(times, "DEST", tmp_path)
    monkeypatch.setattr(times, "targets", lambda: ["teacher"])
    calls = []

    def child(command):
        calls.append(command)
        return b'{"teacher": {"trace": "verified"}}'

    monkeypatch.setattr(times.subprocess, "check_output", child)
    result = tmp_path / "teacher.json"
    result.write_text('{"trace": "verified"}')
    assert times.verified() == {"teacher": {"trace": "verified"}}
    assert calls == [[str(fake), "-B", "-m", "detection.depth.times"]]
    result.write_text('{"trace": "changed"}')
    with pytest.raises(AssertionError):
        times.verified()
    monkeypatch.setattr(times, "targets", lambda: ["teacher", "d06-e08"])
    with pytest.raises(AssertionError):
        times.verified()


def test_observed_clock_uses_the_cumulative_queue_and_first_phoneme():
    from detection.cadence.score import queued
    from detection.depth.latency import score

    r = {
        "id": "clip",
        "samples": 16000,
        "events": [{"label": 1, "times": [230, 400], "first": 240}],
    }
    out = {
        "id": "clip",
        "samples": 16000,
        "packets": 50,
        "shift": 0,
        "events": {"100-primary": [{"time": 300, "label": 1, "active": []}]},
    }
    cfg = {"ms": 100, "tier": "primary", "extension": 240}
    waits = np.full(50, 8.0)
    assert score(r, out, cfg, waits) == ([1], [[230, 540]], [8.0])
    costs = waits.copy()
    costs[13] = 33
    waits = queued(costs, [50])
    assert score(r, out, cfg, waits) == ([0], [[250, 540]], [21.0])
    waits[14] = 20
    assert score(r, out, cfg, waits)[0] == [1]
    r["events"][0]["first"] = None
    assert score(r, out, cfg, waits)[0] == [0]
