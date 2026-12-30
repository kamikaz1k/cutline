"""Compare the native Metal port with the frozen reference and the PCM editor.

Run from the POC root with the offline .trainenv Python (see check-tuned.sh).
No labels are used to generate edits. Playback is checked on the source clock.
"""
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

from detection.cadence.artifacts import locked
from detection.cadence.policy import Gate
from detection.nemotune.editor import HalfBlockEditor

ROOT = Path("artifacts")
PAIR = ROOT / "podcasts/paired"
CHECK = ROOT / "podcasts/checks"
TRACES = ROOT / "detection/cadence20/continuous"


def compare_coverage(meta, log, original, port, service):
    """Hold the source, edit guard, thresholds and processing times constant."""
    from detection.cadence.stream import audio, queued, stats

    reference, _ = audio("test")
    assert reference["pcmSha256"] == log["sha"]
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    frozen = json.loads((TRACES / "test-scores.json").read_text())
    assert frozen["source"] == log["sha"]
    recorded = queued(service / 1e6, [len(service)])
    for config in locked()["settings"]:
        if config["tier"] != "primary" or config["hop"] != 20:
            continue
        ms = config["ms"]
        a = meta["events"][str(ms)]
        b = log["alerts"][str(ms)]
        assert [v[0] for v in a] == [v[0] for v in b], "Missing or additional alert"
        offsets = [y[1] - x[1] for x, y in zip(a, b, strict=True)]
        assert max(map(abs, offsets), default=0) <= 20, "Drift exceeded one decision"
        for name, wait in (("recorded costs", recorded), ("prebuffered", np.zeros_like(recorded))):
            before = stats(reference, scorer, ms, config, a, original, wait, 10)
            after = stats(reference, scorer, ms, config, b, port, wait, 10)
            if name == "recorded costs":
                known = frozen["results"]["10"][str(ms)]["primary"]
                assert all(known[k] == v for k, v in before.items()), "Research replay changed"
            for field in ("matched", "unmatchedByTick", "alerts", "words"):
                assert before[field] == after[field], (field, before[field], after[field])
            for field in ("accepted", "full", "open"):
                assert abs(before[field] - after[field]) <= 1, (field, before[field], after[field])
            print(ms, "ms", name, "on time (MLX / native)", before["accepted"], after["accepted"],
                  "of", after["words"], "whole", before["full"], after["full"],
                  "extra exposure (ms)", after["pastMS"] - before["pastMS"])


def verify_rapid(long):
    name = "test" if long else "mix"
    ref = TRACES / (name + "-step8")
    native = PAIR / ("native-rapid-long" if long else "native-rapid")
    log = json.loads(native.with_suffix(".json").read_text())
    meta = json.loads(ref.with_suffix(".json").read_text())
    assert meta["trace"] == hashlib.sha256(ref.with_suffix(".npz").read_bytes()).hexdigest()
    assert log["sha"] == meta["stamp"]["pcm"]
    with np.load(ref.with_suffix(".npz")) as f:
        expected = f["scores"]
        service = f["serviceNS"]
    actual = np.fromfile(native.with_suffix(".f32"), dtype="<f4").reshape(-1, 15, 5)
    assert expected.shape == actual.shape == (log["frames"] * 4, 15, 5)
    assert np.isfinite(actual).all()
    ratio = np.linalg.norm(expected - actual) / np.linalg.norm(expected)
    print(name, len(actual), "ticks. Relative score error", round(float(ratio), 7))
    assert ratio < 0.01, "Inspect encoder, inputs and head"
    for rule in locked()["settings"]:
        ms = str(rule["ms"])
        if rule["tier"] != "primary" or rule["hop"] != 20:
            continue
        gate = Gate(rule)
        calls = [v for i, z in enumerate(actual, 1) if (v := gate.step(z, i * 20))]
        assert calls == log["alerts"][ms], "Swift alert policy disagrees with Python given the same scores"
        baseline = {tuple(v) for v in meta["events"][ms]}
        seen = {tuple(v) for v in calls}
        print(ms, "ms", len(baseline & seen), "identical alerts",
              "reference only", sorted(baseline - seen)[:8], "native only", sorted(seen - baseline)[:8])
        if not long:
            assert calls == meta["events"][ms]
    if long:
        compare_coverage(meta, log, expected, actual, service)
    return actual


def expected_mutes(rule, scores, samples):
    # Render a nonzero constant to recover the exact muted sample coordinates.
    # Model execution already completed ahead of playback in this player.
    out = bytearray()
    mask = HalfBlockEditor(out.extend, rule["ms"], rule["extension"])
    gate = Gate(rule)
    for i, z in enumerate(scores, 1):
        t = i * 20
        mask.push(b"\x01\x00" * 320, t, gate.step(z, t), z, 0)
    result = np.frombuffer(out, "<i2")[:samples]
    assert len(result) == samples
    edges = np.flatnonzero(np.diff(np.r_[False, result == 0, False]))
    assert np.all(edges % 16 == 0)
    return (edges.reshape(-1, 2) // 16).tolist()


def verify_player(scores, device=None):
    on_mac = json.loads((CHECK / "tuned-player.json").read_text())
    for rule in locked()["settings"]:
        if rule["tier"] != "primary" or rule["hop"] != 20:
            continue
        ms = str(rule["ms"])
        stream = on_mac[ms + " ms"]
        assert stream["frames"] == 815520 and stream["rate"] == 16000 and stream["peakBlocks"] <= 25
        expected = expected_mutes(rule, scores, stream["frames"])
        assert stream["replacements"] == expected, (ms, stream["replacements"], expected)
        if device:
            actual = json.loads(device.read_text())["streams"]["tuned-" + ms]
            assert actual["replacements"] == expected, (ms, actual["replacements"], expected)
        print(ms, "ms, exact playback intervals", expected)
    switched = on_mac["switch"]
    assert switched["frames"] == 815520 - 530000 and len(switched["segments"]) == 5
    assert [v["lookaheadMS"] for v in switched["segments"]] == [500, 100, 250, 500, 500]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--device", type=Path)
    args = parser.parse_args()
    verify_player(verify_rapid(False), args.device)
    if args.long:
        verify_rapid(True)
