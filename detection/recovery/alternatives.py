"""Compare fixed secondary conditions on uninterrupted audio without rerunning a speech model."""

import runpy
from types import SimpleNamespace

import numpy as np

from ..bird_io import digest, read
from ..bird_listen import render
from ..earlybird_corpus import write
from .calibrate import LOCK, locked
from .common import BUDGETS, OUT
from .continuous import DEST, audio, charged, report
from .decision import apply
from .grading import adaptive
from .live import Gate
from .native import Stream
from .stream import ALTERNATIVES, EXTRA_CONFIG, setting


def compare(source):
    locked()
    ref, pcm = audio(source)
    recording = DEST / (source + ".npz")
    meta = read(recording.with_suffix(".json"))
    assert digest(recording) == meta["sha"] and ref["pcmSha256"] == meta["pcm"]
    assert read(EXTRA_CONFIG)["selection"] == digest(LOCK)
    with np.load(recording, allow_pickle=False) as f:
        m, x, sound, svc = [f[k] for k in ("m", "x", "sound", "svc")]
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    data = SimpleNamespace(m=m, off=np.array([0]), owners=np.zeros(len(m), np.int32))
    budget = read(OUT / "timing.json")["extraMS"]
    groups = {}
    cache = {}
    for ms in BUDGETS:
        group = groups[str(ms)] = {}
        for name in ALTERNATIVES:
            cfg, path = setting(ms, name)
            if path not in cache:
                cache[path] = Stream.load(path).push(m, x, sound, timing=True)
            y, times = cache[path]
            signals = apply(data, y, cfg).get(0, [])
            if source == "mix":
                gate = Gate(cfg)
                assert signals == [
                    a for j in range(len(m)) if (a := gate.push(m[j], y[j], 20 + j * 80))
                ]
            delays = charged(svc, times.astype(float) + budget)
            row = report(ref, adaptive(ms), signals, m, delays, ms, scorer)
            if source == "mix":
                row["audio"] = render(DEST / f"{name}-{ms}.wav", pcm, row["cuts"])
            group[name] = row
        if source == "mix":
            path = DEST / "mix-layers.json"
            assert read(path)["pcm"] == meta["pcm"]
            scores = read(DEST / "mix-layers-scores.json")
            assert scores["evidence"] == digest(path)
            row = scores["results"][str(ms)]["measured"]
            row["audio"] = render(DEST / f"layers-{ms}.wav", pcm, row["cuts"])
            group["layers"] = row
        print(
            source,
            ms,
            {k: [s["accepted"], s["open"], s["controlMS"]] for k, s in group.items()},
            flush=True,
        )
    write(
        DEST / (source + "-alternatives.json"),
        {"source": meta["pcm"], "selection": digest(LOCK), "results": groups},
    )


if __name__ == "__main__":
    for source in ("mix", "test"):
        compare(source)
