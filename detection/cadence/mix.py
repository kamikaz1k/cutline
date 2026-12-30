"""Playback-only private demonstration data for the original 51-second mix."""

import base64
import hashlib
import wave
from http.server import ThreadingHTTPServer

import numpy as np

from ..recovery.continuous import audio
from .artifacts import LOCK, locked
from .history import previous_audio
from .paths import BUDGETS, ROOT, digest, read
from .policy import CAPS


def edits(item, x, check=False):
    y = x.copy()
    for a, b in item["cuts"]:
        assert 0 <= a < b <= int(np.ceil(len(x) / 16))
        y[a * 16 : b * 16] = 0
    if check:
        assert hashlib.sha256(y).hexdigest() == item["pcm"]
        path = ROOT / "continuous" / item["file"]
        assert path.parent == ROOT / "continuous" and digest(path) == item["wav"]
        with wave.open(str(path), "rb") as f:
            assert (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) == (
                1,
                2,
                16000,
                len(x),
            )
            assert f.readframes(len(y)) == y.tobytes()
    return {k: item[k] for k in ("accepted", "full", "open", "cuts", "controlMS")}


def player():
    locked()
    ref, pcm = audio("mix")
    old = previous_audio("mix")
    doc = read(ROOT / "continuous/mix-scores.json")
    assert doc["lock"] == digest(LOCK) and doc["source"] == ref["pcmSha256"]
    assert len(pcm) == 815520 and len(ref["clips"]) == 12
    methods = {}
    for g, sc in old.items():
        group = methods[g] = {}
        for ms in BUDGETS:
            rows = doc["results"][str(g)][str(ms)]
            block = group[ms] = {"prior": edits(sc[ms], pcm)}
            for tier in CAPS[ms]:
                block[tier] = edits(rows[tier], pcm, check=True)
    pieces = []
    for clip in ref["clips"]:
        t = clip["events"][0] if clip["events"] else None
        pieces.append(
            {
                "start": clip["a"],
                "end": clip["b"],
                "type": clip["kind"],
                "target": [t["a"], t.get("first", t["a"]), t["b"]] if t else None,
            }
        )
    return {
        "clips": pieces,
        "duration": len(pcm) / 16,
        "rate": 16000,
        "scores": methods,
        "samples": base64.b64encode(pcm.tobytes()).decode("ascii"),
    }


def serve(local=False, port=8772, preview=False):
    from listening.serve import addresses, handler

    host, allowed = ("127.0.0.1", {"127.0.0.1"}) if local else addresses()
    page = (ROOT / ("story-preview.html" if preview else "story.html")).read_bytes()
    if not (len(page) < 3_000_000 and b"data-cutline-private" in page):
        raise ValueError("Expected the private Cutline report")
    app = handler(allowed, [], {}, worker=None, comparison=page)
    with ThreadingHTTPServer((host, port), app) as srv:
        print(f"Private playback only http://{host}:{srv.server_port}/", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", action="store_true")
    p.add_argument("--preview", action="store_true", help="Use the local in-progress edition")
    p.add_argument("--port", type=int, default=8772)
    args = p.parse_args()
    serve(args.local, args.port, args.preview)
