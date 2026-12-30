"""Personal, read-only A/B listening test on public-domain-tagged examples."""

import argparse
import base64
import hashlib
import json
import random
import shutil
import subprocess
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from listening.serve import comparison_policy, device_ips, handler
from ..earlybird_corpus import pcm
from .audibility import silence
from .fresh_score import FRESH, GRADES, labels
from .shared import BUDGETS, ROOT, digest, read, write

TEMPLATE = Path("scripts/student_listen.html")
PAGE = ROOT / "phone-listening.html"
MARKER = "/* PRIVATE E01 LISTENING DATA */"
NAMES = ("staged", "rapid", "direct")
ORDER = 12292026


def packed(tag, include_student=False):
    controls = tag == "confusable"
    assert controls or tag == "held"
    records = {}
    methods = NAMES + (("student",) if include_student else ())
    for name in methods:
        for ms in (500,) if name == "direct" else BUDGETS:
            meta = read(GRADES / f"{name}-{tag}.json")[str(ms)]["app"]
            path = GRADES / meta["file"]
            assert digest(path) == meta["sha"]
            records[name, ms] = {r["id"]: r for r in read(path)["clips"]}
    # Choose all eligible positive clips, plus every public-domain-tagged
    # matched control on which a baseline interrupted clean speech at 500 ms.
    result = []
    for row in labels(tag):
        if row["tag"] != "public domain":
            continue
        if controls and not (
            row["agrees"] and any(records[n, 500][row["id"]]["extra"] for n in NAMES)
        ):
            continue
        assert bool(row["events"]) != controls
        x = pcm(row)
        votes = {}
        for (name, ms), lookup in records.items():
            rec = lookup[row["id"]]
            assert rec["samples"] == len(x) and rec["shift"] == 0
            cuts = [[int(round(a * 16)), int(round(b * 16))] for a, b in rec["cuts"]]
            assert all(0 <= a < b <= len(x) for a, b in cuts)
            actual = np.rint(silence(x, rec["cuts"]) * 32768).astype("<i2")
            votes.setdefault(ms, {})[name] = {
                "segments": cuts,
                "n": len(rec["words"]),
                "good": sum(w["accepted"] for w in rec["words"]),
                "open": sum(w["open"] for w in rec["words"]),
                "sha": hashlib.sha256(actual).hexdigest(),
            }
        raw = np.rint(x * 32768).astype("<i2").tobytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        result.append(
            dict(
                audio=base64.b64encode(raw).decode("ascii"),
                n=len(row["events"]),
                samples=len(x),
                edits=votes,
                agreed=row["agrees"],
            )
        )
    assert len(result) == (5 if controls else 19)
    return result


def build(include_student=False):
    from .editor_check import validate_player

    assert validate_player()["verified"] == 114
    examples = packed("held", include_student) + packed("confusable", include_student)
    assert sum(x["n"] for x in examples) == 22
    assert sum(x["samples"] for x in examples) == 1470720
    rng = random.Random(ORDER)
    rng.shuffle(examples)
    # Start with a useful audible difference. All 24 examples remain available.
    examples.sort(
        key=lambda x: len({d["sha"] for d in x["edits"][500].values()}), reverse=True
    )
    payload = json.dumps(examples, allow_nan=False, separators=(",", ":"))
    assert "<" not in payload and "MSP-" not in payload and "path" not in payload
    template = TEMPLATE.read_text()
    assert template.count(MARKER) == 1
    raw = template.replace(MARKER, payload).encode()
    assert len(raw) < 5_000_000
    comparison_policy(raw)
    temp = PAGE.with_suffix(".partial")
    temp.write_bytes(raw)
    temp.replace(PAGE)
    write(
        FRESH / "listening.json",
        dict(
            sha=digest(PAGE),
            examples=len(examples),
            targets=22,
            student=include_student,
            source=digest(TEMPLATE),
        ),
    )
    print("Private player", len(examples), "examples", len(raw), "bytes", digest(PAGE))


def personal(data):
    """Permit the host and the single active iOS peer of the same Tailscale user."""
    host, allowed = device_ips(data)
    active = {
        ip
        for peer in data.get("Peer", {}).values()
        if peer.get("Online")
        and peer.get("UserID") == data["Self"]["UserID"]
        and peer.get("OS", "").lower() == "ios"
        for ip in peer.get("TailscaleIPs", [])
        if ip in allowed and ip != host
    }
    if len(active) != 1:
        raise RuntimeError("Cannot uniquely identify the currently active iOS peer.")
    return host, {host, *active}


def serve(port, local=False):
    rec = read(FRESH / "listening.json")
    assert rec["source"] == digest(TEMPLATE) and rec["sha"] == digest(PAGE)
    content = PAGE.read_bytes()
    if local:
        host, allowed = "127.0.0.1", {"127.0.0.1"}
    else:
        cmd = (
            shutil.which("tailscale")
            or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
        )
        host, allowed = personal(
            json.loads(subprocess.check_output([cmd, "status", "--json"], timeout=12))
        )
    assert 0 < len(allowed) <= 2
    app = handler(allowed, [], {}, worker=None, comparison=content)
    with ThreadingHTTPServer((host, port), app) as server:
        print(
            f"Read-only listening at http://{host}:{port}/ ({len(allowed)} devices)",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "serve"))
    p.add_argument("--student", action="store_true")
    p.add_argument("--port", type=int, default=8773)
    p.add_argument("--local", action="store_true")
    opts = p.parse_args()
    if opts.action == "build":
        build(opts.student)
    else:
        serve(opts.port, opts.local)
