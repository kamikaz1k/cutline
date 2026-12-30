"""Reproducible, local-only listening check on the existing 51-second phone mix."""

import hashlib
import math
import runpy
import wave
from pathlib import Path

import numpy as np

from .bird_data import BUDGETS, PILOT, WEIGHTS, read
from .bird_end import endpoint, merged, reach
from .bird_presets import replay
from .bird_replay import BASE, run_stream, speed
from .earlybird_corpus import digest, write


def render(path, x, cuts):
    """Hard silence on exactly the scored samples. Keep every other sample bit-identical."""
    y = x.copy()
    for a, b in cuts:
        assert a % 20 == 0 and 0 <= a < b
        y[a * 16 : b * 16] = 0
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, len(y), "NONE", "not compressed"))
        f.writeframes(y.tobytes())
    with wave.open(str(path)) as f:
        assert f.getnframes() == len(x)
        assert f.readframes(len(x)) == y.tobytes()
    return digest(path)


def listen():
    import mlx.core as mx

    from .bird_live import load_detector

    mx.set_cache_limit(96 * 2**20)
    cfg = WEIGHTS / "detector.json"
    preset = read(cfg)
    detector = load_detector(cfg)
    ref = read(BASE / "mix-reference.json")
    other = read(BASE / "mix-nemotron.json")
    assert ref["pcmSha256"] == other["pcmSha256"]
    src = Path("podcasts/App/Resources/PodcastMix.wav")
    with wave.open(str(src)) as f:
        assert (f.getnframes(), f.getframerate(), f.getnchannels(), f.getsampwidth()) == (
            ref["samples"],
            16000,
            1,
            2,
        )
        data = f.readframes(f.getnframes())
    assert hashlib.sha256(data).hexdigest() == ref["pcmSha256"]
    folder = PILOT / "listen"
    folder.mkdir(exist_ok=True)
    detector.warm()
    x = np.frombuffer(data, dtype="<i2")
    length = math.ceil(len(x) / 16)
    n = 1 + math.ceil((length + 3000 - 20) / detector.hop)
    actual, costs, svc, scores = run_stream(detector, x.astype("f") / 32768, n)
    events = [{"label": c, "heard": t, "ready": t + math.ceil(costs[t])} for c, t in actual]
    player = runpy.run_path("podcasts/Scripts/score-earlybird.py")
    summary = {
        "config": digest(cfg),
        "source": str(src),
        "pcm": ref["pcmSha256"],
        "time": speed(svc),
        "edits": {},
    }
    for ms in BUDGETS:
        summary["edits"][ms] = {}
        for name, alerts in [("earlybird", events), ("nemotron", other["alerts"])]:
            fixed, _ = player["score"](ref, alerts, ms)
            cuts = fixed["player"]["cuts"]
            path = folder / f"{name}-{ms}.wav"
            summary["edits"][ms][name] = {
                "accepted": fixed["matching"]["accepted"],
                "full": fixed["matching"]["full"],
                "controlMS": fixed["player"]["controlMS"],
                "cuts": cuts,
                "sha256": render(path, x, cuts),
            }
        profile = preset["profiles"][f"delay{ms}_f20"]
        obs = replay(scores, svc, profile, detector.hop)
        spans = []
        for _, t in obs["signals"]:
            wait = math.ceil(obs["costs"][t])
            end = endpoint(t, ms, wait, obs["trace"][t], profile["extension"])
            spans.append((reach(t, ms, wait), min(length, end)))
        cuts = merged(spans)
        path = folder / f"adaptive-{ms}.wav"
        summary["edits"][ms]["adaptive"] = {"cuts": cuts, "sha256": render(path, x, cuts)}
        print(
            ms,
            [(k, d.get("accepted"), len(d["cuts"])) for k, d in summary["edits"][ms].items()],
            flush=True,
        )
    write(folder / "cuts.json", summary)


if __name__ == "__main__":
    listen()
