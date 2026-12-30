"""Small playback-only outputs, bound to the existing 16 kHz research tracks.

Use the original lab's 20 ms edit grid for all three methods. The phone can
play recorded decisions instantly. Full episodes use the actual native model.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "artifacts/detection/cadence20/continuous"
RES = ROOT / "podcasts/App/Resources"
TARGET = RES / "TunedReplay.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def track(name):
    source = RES / ("PodcastMix.wav" if name == "mix" else "ComparisonTest.wav")
    pcm = source.read_bytes()[44:]
    key = hashlib.sha256(pcm).hexdigest()
    score = json.loads((DATA / f"{name}-scores.json").read_text())
    log = DATA / f"{name}-step8.json"
    meta = json.loads(log.read_text())
    assert score["source"] == key == meta["stamp"]["pcm"]
    assert score["lock"] == digest(DATA.parent / "selection.json")
    assert score["processing"]["step8"]["trace"] == digest(log)
    assert meta["trace"] == digest(log.with_suffix(".npz"))
    with np.load(log.with_suffix(".npz")) as f:
        costs = f["serviceNS"]
    ready, clock = {}, 0
    for i, cost in enumerate(costs):
        tick = (i + 1) * 20
        clock = max(clock, tick * 1_000_000) + int(cost)
        ready[tick] = (clock + 999_999) // 1_000_000
    budgets = {}
    for ms in ("100", "250", "500"):
        assert meta["live"][ms] == "primary"
        r = score["results"]["20"][ms]["primary"]
        alerts = [dict(label=c, heard=t, ready=ready[t], final=False) for c, t in meta["events"][ms]]
        assert len(alerts) == r["alerts"]
        muted = bytearray(pcm)
        for a, b in r["cuts"]:
            muted[a * 32 : b * 32] = bytes(min(b * 32, len(pcm)) - a * 32)
        assert hashlib.sha256(muted).hexdigest() == r["pcm"]
        budgets[ms] = dict(alerts=alerts, cuts=r["cuts"], muted=r["pcm"])
    return key, budgets


if __name__ == "__main__":
    data = dict(track(name) for name in ("mix", "test"))
    assert len(data) == 2
    text = json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n"
    if "--check" in sys.argv:
        assert TARGET.read_text() == text
    else:
        TARGET.write_text(text)
