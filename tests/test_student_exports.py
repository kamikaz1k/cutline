"""Offline checks for the compact inference files and the live validation counters."""

import numpy as np
import pytest

from scripts import export_student_bundle as bundle
from scripts import run_student_checks as checks
from scripts import student_results


def test_serial_timing_requires_the_same_edit_decisions_as_the_report():
    stats = {
        "n": 2,
        "hours": 1,
        "accepted": 1,
        "full": 0,
        "open": 1,
        "extra": 1,
        "edits": 2,
        "outsideMS": 320,
    }
    sample = {
        "batch": {"app": stats.copy()},
        "serial": {"app": stats.copy()},
        "alerts": {"serial": 2, "batch": 2, "same": 2, "appEditDiff": 0},
    }
    trial = {"ms": 500, "held": sample, "other": sample}
    report = {
        "cells": {
            f"{tag}-500-app": {"student": {"stats": stats}} for tag in ("held", "other")
        }
    }
    student_results.verify_replay(trial, report, "student")
    sample["serial"]["app"]["outsideMS"] = 280
    with pytest.raises(ValueError, match="Different playback"):
        student_results.verify_replay(trial, report, "student")
    sample["alerts"]["appEditDiff"] = 1
    student_results.verify_replay(trial, report, "student")
    sample["batch"]["app"]["accepted"] = 0
    with pytest.raises(ValueError, match="published"):
        student_results.verify_replay(trial, report, "student")


def test_replay_distinguishes_one_tick_of_score_drift_from_a_gate_error():
    from scripts.student_stream_check import detail

    rule = {"mode": "broad", "threshold": 1.0, "smooth": 0, "penalty": 0, "hop": 20}
    a = np.zeros((4, 15, 5), np.float32)
    a[1:, :, 2] = 1.02
    b = a.copy()
    b[1, :, 2] = 0.99
    audit = detail(rule, a, b, [[3, 40]], [[3, 60]])
    assert audit["sameGateDecisions"] is True
    earlier, later = audit["differentTicks"]
    assert (earlier["ms"], later["ms"]) == (40, 60)
    assert earlier["batch"]["distance"] > 0 > earlier["serial"]["distance"]
    with pytest.raises(ValueError, match="gate"):
        detail(rule, a, b, [[3, 40]], [[3, 40]])


def make_encoder(directory):
    data = {f"input.{j}": np.ones(1, dtype=np.float32) for j in range(6)}
    layers = {
        f"{i}.{k}": np.zeros(2, dtype=np.float16) for i in range(6) for k in range(8)
    }
    original = directory / "base.npz"
    changed = directory / "updated.npz"
    np.savez(original, **data, **layers)
    np.savez(changed, **{key: value + np.float16(3) for key, value in layers.items()})
    return original, changed


def test_student_inference_bundle_preserves_fixed_inputs_and_updates_all_layers(
    tmp_path,
):
    original, changed = make_encoder(tmp_path)
    base = bundle.prepare_encoder(original, original)
    current = bundle.prepare_encoder(original, changed)
    assert len(base) == len(current) == 54
    for k in base:
        if k.startswith("input."):
            np.testing.assert_array_equal(current[k], base[k])
        else:
            np.testing.assert_array_equal(current[k], base[k] + 3)
    np.savez(changed, unrelated=np.ones(3))
    with pytest.raises(ValueError, match="Incomplete"):
        bundle.prepare_encoder(original, changed)


def test_switchable_profiles_share_encoders_without_changing_weights(tmp_path):
    import json

    from scripts import compact_profiles as package

    original, changed = make_encoder(tmp_path)
    meta = {
        "classes": ["a", "b"],
        "labels": {"b": 1},
        "cooldownMs": 720,
        "sampleRate": 16000,
        "stepSamples": 320,
        "rules": {},
        "models": {},
    }
    for ms in (100, 250, 500):
        label = f"model-{ms}"
        root = tmp_path / label
        root.mkdir()
        speech = bundle.prepare_encoder(original, changed if ms == 250 else original)
        np.savez(root / "speech.npz", **speech)
        np.savez(root / "head.npz", weight=np.array([ms], np.float32))
        meta["rules"][str(ms)] = {"name": label, "ms": ms}
        files = {
            p.name: {"sha256": student_results.sha(p), "bytes": p.stat().st_size}
            for p in root.iterdir()
        }
        meta["models"][label] = {
            "files": files,
            "weightsBytes": sum(v["bytes"] for v in files.values()),
        }
    (tmp_path / "detector.json").write_text(json.dumps(meta))
    archive = tmp_path / "profiles.zip"
    archive.write_bytes(package.assemble(tmp_path))
    data = package.verify(tmp_path, archive)
    assert data["encoders"] == 2 and data["sharedBytes"] < data["standaloneBytes"]
    for ms in (100, 250, 500):
        config, rule, speech, head = package.load_profile(archive, ms)
        assert config["stepSamples"] == 320
        assert ms == rule["ms"] == head["weight"].item()
        assert np.all(speech["0.0"] == (3 if ms == 250 else 0))
    (tmp_path / "model-500/head.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="Mismatch"):
        package.verify(tmp_path, archive)
    with pytest.raises(ValueError, match="changed"):
        package.assemble(tmp_path)


def test_materialization_check_only_and_no_silent_overwrites(tmp_path):
    dest = tmp_path / "encoder.npz"
    with pytest.raises(FileNotFoundError):
        bundle.materialize(dest, b"abc", True)
    assert not dest.exists()
    bundle.materialize(dest, b"abc", False)
    bundle.materialize(dest, b"abc", True)
    with pytest.raises(ValueError, match="differs"):
        bundle.materialize(dest, b"def", False)
    assert dest.read_bytes() == b"abc"


def test_missing_words_use_the_original_class_and_matching_window():
    from scripts.student_misses import reason

    word = {"accepted": 0, "matched": 0, "a": 40, "b": 100, "label": 1}
    rule = {"ms": 500, "threshold": 3.0}
    ticks = np.array([20, 40, 60, 1100, 1120])
    values = np.array([[4.0, 0.0], [1.0, 0.0], [1.0, 2.0], [1.0, 0.0], [5.0, 0.0]])

    def cause(alerts):
        return reason(
            word, rule, alerts, (values, values.max(1), values.argmax(1) + 1, ticks)
        )

    assert cause([[1, 20], [1, 1120]]) == "below"
    assert cause([[1, 1100]]) == "assigned"
    values[2] = [3.0, 4.0]
    assert cause([[2, 60]]) == "outscored"
    values[2] = [3.0, 2.0]
    assert cause([[1, 20]]) == "cooldown"
    word.update(matched=1, t=520, p=49)
    assert cause([]) == "late"
    word.update(p=50)
    assert cause([]) == "short"
    word.update(accepted=1)
    assert cause([]) == "timely"


def test_progress_counters_count_the_shared_frozen_encoder_once():
    settings = [
        {"name": x}
        for x in (
            "labels-4",
            "rapid-4",
            "both-4",
            "features-6",
            "original-6",
            "original-6",
        )
    ]
    assert checks.inference_groups({"settings": settings}) == 3
    assert checks.inference_groups({"settings": settings[-2:]}) == 1
    assert checks.parse_inference("test ['original-6'] 256 10610 27.1\n") == (
        "'original-6'",
        256,
    )
    assert checks.parse_inference("test ['labels-4', 'rapid-4'] 10610 10610 260.2") == (
        "'labels-4', 'rapid-4'",
        10610,
    )
    assert checks.parse_inference("test ['features-6'] 12000 10610 2.3") is None
    assert checks.parse_inference("dev ['labels-4'] 512 9196 1.0") is None
    assert checks.parse_inference("noise 100 / 200") is None


def test_replay_progress_counts_whole_conversations_at_their_actual_duration():
    def minutes(n):
        return {"samples": n * 16000 * 60}

    replay = checks.ReplayProgress(
        {"held": [minutes(1), minutes(2)], "long": [minutes(27)]},
        ["rapid-6", "labels-4", "rapid-6"],
    )
    assert (replay.minutes, replay.total) == (60, 6)
    assert replay.record("held labels-4 2 / 2 23.0\n") == {
        "local_done": 2,
        "audio_done": 3,
    }
    assert replay.record("long rapid-6 1 / 1 2.2") == {
        "local_done": 6,
        "audio_done": 60,
    }
    assert replay.record("held labels-4 2 / 1 0.2") is None
    assert replay.record("long labels-4 0 / 1 0.2") is None
    assert replay.record("long both-4 1 / 1 0.2") is None


def test_offline_checks_only_run_pinned_development_before_test():
    plan = {n: (idx, cmd) for idx, n, _, cmd in checks.STAGES}
    assert plan["select"] == (0, "evaluate dev")
    assert plan["infer-test"] == (1, "predict test")
    assert [idx for idx, *_ in checks.STAGES] == list(range(-1, 16))
    assert plan["report"] == (15, "report --complete --student")
    assert all(
        "train" not in cmd and "fit" not in cmd for _, _, _, cmd in checks.STAGES
    )


def sample_study():
    selection = {"settings": [], "primary": {}}
    summary = {"results": []}
    limits = {str(ms): [200, 6, 3] for ms in student_results.DELAYS}
    for ms in student_results.DELAYS:
        for tier in student_results.TIERS:
            for i, arm in enumerate(student_results.ARMS):
                tag = f"{arm}-6"
                rule = {"ms": ms, "tier": tier, "name": tag}
                selection["settings"].append(rule)
                chosen = not i and tier == "primary"
                if chosen:
                    selection["primary"][str(ms)] = rule
                s = {
                    "n": 938,
                    "accepted": 189 if i == 3 else 190,
                    "full": 10,
                    "open": 400,
                    "ordinary": 7 if i == 1 else 6,
                    "confusable": 4 if i == 2 else 3,
                    "unmatched": 5,
                    "private_path": "/should-never-appear",
                }
                summary["results"].append(
                    {
                        "ms": ms,
                        "tag": tag,
                        "tier": tier,
                        "focus": chosen,
                        "stats": s,
                        "change": {
                            "net": -21,
                            "netPass": s["accepted"] - 200,
                            "ordinary": s["ordinary"] - 6,
                            "confusable": s["confusable"] - 3,
                        },
                        "within": i not in (1, 2),
                        "retain": i not in (1, 2, 3),
                    }
                )
    return summary, selection, limits


def test_study_is_numeric_and_tests_both_alert_limits():
    summary, selection, limits = sample_study()
    result = student_results.summarize(summary, selection, limits)
    assert "/should-never-appear" not in repr(result)
    assert result["500"]["referenceOpen"] == 379
    assert [r["retained"] for r in result["500"]["primary"].values()] == [1, 0, 0, 0, 1]
    assert result["100"]["primary"]["labels"]["chosen"] == 1
    assert result["100"]["strict"]["labels"]["chosen"] == 0
    summary["results"][1]["within"] = True
    with pytest.raises(ValueError, match="Stale"):
        student_results.summarize(summary, selection, limits)


def test_study_rejects_mixed_reference_clocks():
    summary, selection, limits = sample_study()
    summary["results"][4]["change"]["net"] -= 1
    with pytest.raises(ValueError, match="Incumbent"):
        student_results.summarize(summary, selection, limits)


def test_study_rejects_test_score_selection_or_missing_data():
    summary, selection, limits = sample_study()
    summary["results"][1]["focus"] = True
    with pytest.raises(ValueError, match="Stale"):
        student_results.summarize(summary, selection, limits)
    summary["results"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        student_results.summarize(summary, selection, limits)


def test_summary_matches_detailed_replay_and_rendered_table(tmp_path, monkeypatch):
    import json

    from scripts import export_phone_report as report

    summary, selection, limits = sample_study()
    monkeypatch.setattr(report, "BASE", tmp_path)
    (tmp_path / "phone.json").write_text(json.dumps({"limits": limits}))
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    summary["selection"] = student_results.sha(path)
    path.with_suffix(".sha256").write_text(summary["selection"] + "\n")
    results = tmp_path / "results"
    results.mkdir()
    for row in summary["results"]:
        row["file"] = f"{row['tag']}-{row['ms']}-{row['tier']}.json"
        outcome = results / row["file"]
        if row["focus"]:
            row["stats"].update(
                misses=648, matchedLate=75, matchedShort=25, pastMS=16000
            )
            row["change"].update(addedPass=30, lostPass=40)
            row["intervals"] = {"targets": {"passPP": [-1.7, 1.9]}}
            row["sensitivity"] = {"12": {"accepted": 135}, "20": {"accepted": 92}}
        outcome.write_text(json.dumps({"stats": row["stats"]}))
        row["sha256"] = student_results.sha(outcome)
    (results / "summary.json").write_text(json.dumps(summary))
    markdown = report.student_table()
    assert "135 / 92" in markdown and "Labels only · 6" in markdown
    assert "Stricter" in markdown and "Over limit" in markdown
    assert "should-never-appear" not in markdown
    outcome.write_text("{}")
    with pytest.raises(ValueError, match="test replay"):
        report.student_table()
