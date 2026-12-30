"""Read-only, private replay of the 51-second podcast mix at three lookaheads."""

import argparse
import base64
import hashlib
import json
import runpy
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from ..cadence.artifacts import LOCK as RAPID_LOCK
from ..cadence.artifacts import locked as rapid_locked
from ..cadence.realtime import batch_events
from ..cadence.stream import render, samples, stats
from ..recovery.continuous import BASE, audio
from ..student.shared import BUDGETS, LIMITS
from .common import ROOT, read, sha, write
from .evaluate import locked, lockfile, result_folder
from .predict import standalone
from .report import REFS, SIZE, main_rows

TEMPLATE = Path("scripts/depth_listen.html")
PAGE = ROOT / "listen.html"
INDEX = ROOT / "listening.json"
MODES = ("primary", "strict", "guard")
COST = 8.0


def trace(tag, ref):
    stem = ROOT / "w4/stream" / (tag + "-mix")
    recorded = read(stem.with_suffix(".json"))
    file = stem.with_suffix(".npz")
    assert recorded["stamp"]["audio"] == ref["pcmSha256"]
    assert recorded["trace"] == sha(file)
    assert recorded["stamp"]["code"] == sha(Path("detection/depth/stream.py"))
    if tag == "teacher":
        assert recorded["stamp"]["selection"] == sha(RAPID_LOCK)
        assert all(recorded["matchesPrior"].values())
    else:
        assert recorded["stamp"]["selection"] == sha(lockfile())
        assert (
            recorded["stamp"]["model"]
            == read(standalone(tag).with_suffix(".json"))["sha256"]
        )
    with np.load(file, allow_pickle=False) as f:
        scores = f["z"]
    assert scores.shape == (2700, 15, 5) and np.isfinite(scores).all()
    return recorded["hits"], scores


def model(ref, pcm, scorer, cfg, events, z):
    ms = cfg["ms"]
    assert all(
        1 <= label <= 5 and t % 20 == 0 and 20 <= t <= 20 * len(z)
        for label, t in events
    )
    times = np.full(len(z), COST)
    result = stats(ref, scorer, ms, cfg, events, z, times, 10)
    # The streaming PCM editor must agree exactly with the merged cut list.
    proof = render(pcm, ms, cfg, z, times, events, result["cuts"], 10)
    assert result["words"] == 8 and result["full"] <= result["accepted"] <= 8
    assert proof["peakBufferMS"] <= ms + 20
    return {**result, **proof}


def references(ref, pcm, scorer):
    rapid = rapid_locked()
    original = read(BASE / "mix-nemotron.json")
    assert ref["pcmSha256"] == original["pcmSha256"] == hashlib.sha256(pcm).hexdigest()
    hits, z = trace("teacher", ref)
    out = {}
    for ms in BUDGETS:
        if ms == 500:
            events = [[e["label"], e["heard"]] for e in original["alerts"]]
            assert all(e["final"] for e in original["alerts"])
            cfg = {"ms": ms, "extension": 240}
            cap = np.zeros_like(z)
        else:
            (cfg,) = [
                c
                for c in rapid["settings"]
                if c["hop"] == 20 and c["ms"] == ms and c["tier"] == "primary"
            ]
            events = hits[str(ms)]
            cap = z
            assert batch_events(cap, cfg) == events
        out[ms] = {
            "name": REFS[ms],
            "bytes": SIZE[ms],
            "benchmark": list(LIMITS[ms]),
            "pass": True,
            **model(ref, pcm, scorer, cfg, events, cap),
        }
    return out


def compile_data():
    doc = locked()
    base = result_folder()
    content = read(base / "summary.json")
    assert content["selection"] == sha(lockfile())
    ref, pcm = audio("mix")
    assert len(samples(pcm)) == 2700 and len(ref["clips"]) == 12
    scorer = runpy.run_path("podcasts/Scripts/score-comparison.py")
    previous = references(ref, pcm, scorer)
    rows = {}
    traces = {}
    for tier in MODES:
        group = rows[tier] = {ms: {"prior": previous[ms]} for ms in BUDGETS}
        for r in main_rows(content, tier) + main_rows(content, tier, True):
            tag, ms = r["tag"], r["ms"]
            if tag not in traces:
                traces[tag] = trace(tag, ref)
            hits, z = traces[tag]
            assert r["sha256"] == sha(base / r["file"])
            (cfg,) = [
                c
                for c in doc["selected"]["per_depth"]
                if c["name"] == tag.removesuffix("-half")
                and c["tier"] == tier
                and c["ms"] == ms
            ]
            events = batch_events(z, cfg)
            if tier == "primary":
                assert hits[str(ms)] == events
            item = model(ref, pcm, scorer, cfg, events, z)
            code = "small" if r["half"] else str(r["depth"])
            assert code not in group[ms]
            result = [r["stats"][k] for k in ("accepted", "ordinary", "confusable")]
            assert r["within"] == all(
                a <= b for a, b in zip(result[1:], LIMITS[ms][1:], strict=True)
            )
            group[ms][code] = {
                **item,
                "name": str(r["depth"])
                + " layers"
                + (" · compact" if r["half"] else ""),
                "epoch": r["epoch"],
                "bytes": r["bytes"],
                "pass": r["within"],
                "benchmark": result,
            }
        assert all(
            set(v) == {"prior", "6", "8", "12", "16", "small"} for v in group.values()
        )
    clips = []
    for clip in ref["clips"]:
        assert len(clip["events"]) <= 1
        event = clip["events"][0] if clip["events"] else None
        clips.append(
            {
                "a": clip["a"],
                "b": clip["b"],
                "type": clip["kind"],
                "target": [event["a"], event.get("first", event["a"]), event["b"]]
                if event
                else None,
            }
        )
    data = {
        "rate": 16000,
        "samples": len(pcm),
        "digest": ref["pcmSha256"],
        "cost": COST,
        "selection": sha(lockfile()),
        "comparison": sha(base / "summary.json"),
        "clips": clips,
        "rows": rows,
    }
    return data, pcm


def build(check=False):
    from listening.serve import comparison_policy

    data, x = compile_data()
    info = {**data, "pcm": base64.b64encode(x.tobytes()).decode("ascii")}
    template = TEMPLATE.read_text()
    assert template.count("__DEPTH_DATA__") == 1
    page = template.replace(
        "__DEPTH_DATA__",
        json.dumps(info, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    ).encode()
    assert len(page) < 2_500_000 and b"data-cutline-private" in page[:2048]
    comparison_policy(page)
    info = json.loads(json.dumps({**data, "html": hashlib.sha256(page).hexdigest()}))
    if check:
        assert page == PAGE.read_bytes() and read(INDEX) == info
    else:
        PAGE.write_bytes(page)
        write(INDEX, info)
    for ms, group in data["rows"]["primary"].items():
        print(ms, "ms", {key: (v["accepted"], v["open"]) for key, v in group.items()})
    print(PAGE, len(page), "bytes")


def serve(port, local):
    from listening.serve import addresses, handler

    info = read(INDEX)
    page = PAGE.read_bytes()
    assert len(page) < 2_500_000 and b"data-cutline-private" in page[:2048]
    assert hashlib.sha256(page).hexdigest() == info["html"]
    assert sha(lockfile()) == info["selection"]
    host, peers = ("127.0.0.1", {"127.0.0.1"}) if local else addresses()
    # This existing comparison handler only permits the owner Mac and its iOS peers.
    # No model, file routes, POST, microphone, transcripts, or remote requests.
    app = handler(peers, [], {}, worker=None, comparison=page)
    with ThreadingHTTPServer((host, port), app) as server:
        print(f"Private comparison http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "check", "serve"))
    p.add_argument("--local", action="store_true")
    p.add_argument("--port", type=int, default=8774)
    args = p.parse_args()
    if args.action == "serve":
        serve(args.port, args.local)
    else:
        build(args.action == "check")
