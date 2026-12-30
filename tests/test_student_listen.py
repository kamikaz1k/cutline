"""Read-only listening page and the independent after-mute transcription check."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

if not Path("artifacts/podcasts/paired/NemoRapid.json").exists():
    pytest.skip("Local build 6 exports required", allow_module_level=True)

from detection.student.audibility import silence, summarize
from detection.student.listen import FRESH, MARKER, PAGE, TEMPLATE, personal
from detection.student.shared import digest, read
from listening.serve import comparison_policy


def test_tailnet_uses_only_one_online_ios_device_of_owner():
    def device(ip, user=7, os="iOS", online=True):
        return dict(TailscaleIPs=[ip], UserID=user, OS=os, Online=online)

    data = {
        "BackendState": "Running",
        "Self": device("100.65.0.1", os="macOS"),
        "Peer": {
            "phone": device("100.65.0.2"),
            "other": device("100.65.0.3", user=10),
            "old": device("100.65.0.4", online=False),
            "computer": device("100.65.0.5", os="macOS"),
        },
    }
    assert personal(data) == ("100.65.0.1", {"100.65.0.1", "100.65.0.2"})
    data["Peer"]["phone"]["Online"] = False
    with pytest.raises(RuntimeError):
        personal(data)
    for key in ["phone", "old"]:
        data["Peer"][key]["Online"] = True
    with pytest.raises(RuntimeError):
        personal(data)


def test_silence_is_sample_exact_and_does_not_mutate_source():
    x = np.ones(128, np.float32)
    y = silence(x, [(1.25, 3.5), (2, 4.125), (6.0, 8.0)])
    assert x.all()
    assert np.array_equal(
        y, np.r_[np.ones(20), np.zeros(46), np.ones(30), np.zeros(32)]
    )
    with pytest.raises(AssertionError):
        silence(x, [(-2, 2)])


def test_retranscription_limits_count_to_uncut_target_multiplicity():
    refs = [
        dict(
            labels=[2, 2, 5, 3],
            agrees=False,
            variants={"uncut": "a", "reference": "b", "staged-500": "c"},
        )
    ]
    result = summarize(refs, {"a": [2, 2, 3, 0], "b": [2, 5], "c": [2, 2, 2, 5, 5]})
    assert result["uncut"]["heard"] == 3
    assert result["reference"]["remaining"] == 1
    out = result["staged-500"]
    assert out["remaining"] == 2 and out["wholeRestored"] == 1
    assert out["introduced"] == 3 and out["agreed"] == 0


def test_local_listening_html_is_complete_and_sample_exact():
    if not PAGE.exists():
        pytest.skip("Optional private listening page")
    receipt = read(FRESH / "listening.json")
    assert receipt["source"] == digest(TEMPLATE)
    assert receipt["sha"] == digest(PAGE)
    before, after = TEMPLATE.read_text().split(MARKER)
    page = PAGE.read_bytes()
    policy = comparison_policy(page)
    assert "connect-src 'none'" in policy and "media-src blob:" in policy
    assert page.startswith(before.encode()) and page.endswith(after.encode())
    body = page[len(before.encode()) : -len(after.encode())]
    assert not any(token in body for token in [b"<", b"MSP-", b"transcript", b"path"])
    records = json.loads(body)
    assert len(records) == 24 and sum(c["n"] for c in records) == 22
    assert sum(not c["n"] for c in records) == 5
    assert sum(c["samples"] for c in records) == 1470720
    for row in records:
        pcm = np.frombuffer(base64.b64decode(row["audio"], validate=True), dtype="<i2")
        assert len(pcm) == row["samples"]
        assert set(row["edits"]) == {"100", "250", "500"}
        for delay, choices in row["edits"].items():
            methods = {"staged", "rapid"}
            if receipt["student"]:
                methods.add("student")
            if delay == "500":
                methods.add("direct")
            assert set(choices) == methods
            for entry in choices.values():
                assert 0 <= entry["good"] + entry["open"] <= entry["n"] == row["n"]
                output = pcm.copy()
                for start, end in entry["segments"]:
                    assert 0 <= start < end <= len(pcm)
                    output[start:end] = 0
                assert hashlib.sha256(output).hexdigest() == entry["sha"]
