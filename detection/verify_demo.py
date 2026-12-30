"""Verify the saved synthetic demo sample by sample and score marked words separately."""

import json
from pathlib import Path
import wave

import numpy as np

from matchbox.vocabulary import LABEL
from .corpus import ROOT, digest, write
from .mask500 import analyze, load_window, crops

SOURCE = Path("apple/Assets/Example.wav")


def read(path):
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("Unexpected PCM format")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")


def check_timing(rec):
    dt = np.asarray(rec["compute_ms"], np.float64)
    if not len(dt) or not np.isfinite(dt).all() or (dt < 0).any():
        raise ValueError("Invalid service times")
    ready = {int(k): v for k, v in rec["wait_ms"].items()}
    if ready.keys() != {t for c, t in rec["events"]}:
        raise ValueError("Missing event time")
    cumulative = dt.cumsum()
    finish = cumulative + np.maximum.accumulate(20 + 80 * np.arange(len(dt)) - (cumulative - dt))
    for tick, wait in ready.items():
        if (tick - 20) % 80 or not np.isclose(finish[(tick - 20) // 80], tick + wait):
            raise ValueError("Incorrect simulated queue time")
    return ready


def verify(x, y, rec, window):
    timing = check_timing(rec)
    if len(y) != len(x) or len(x) != rec["samples"] or rec["playback_ms"] != 500:
        raise ValueError("Changed duration or simulated delay")
    spans = crops(window, rec["events"], timing, len(x))
    if [list(s) for s in spans] != rec["cuts"]:
        raise ValueError("Incorrect mask placement")
    keep = np.ones(len(x), bool)
    for a, b in spans:
        keep[a:b] = False
        if rec["silence"]:
            if y[a:b].any():
                raise ValueError("Leaked speech")
        else:
            if np.abs(y[a:b].astype("i4")).max() > 1800 or np.array_equal(x[a:b], y[a:b]):
                raise ValueError("Unexpected tone segment")
    np.testing.assert_array_equal(y[keep], x[keep])
    if int((~keep).sum()) != rec["edit_samples"]:
        raise ValueError("Changed sample counts")
    return timing


def main():
    window = load_window()
    x = read(SOURCE)
    targets = [e for v in json.loads(SOURCE.with_suffix(".json").read_text()) for e in v["events"]]
    row = dict(
        id="demo",
        words=[e["word"] for e in targets],
        labels=[LABEL[e["word"]] for e in targets],
        times=[[round(e[k] * 1000) for k in ("start", "end")] for e in targets],
        samples=len(x),
    )
    result = {}
    for mode in ("staged", "stagedtext"):
        out = ROOT / f"Example-500-{mode}.wav"
        rec = json.loads(out.with_suffix(".json").read_text())
        if rec["bits"] != 4 or rec["mode"] != mode:
            raise ValueError("Wrong demo settings")
        ready = verify(x, read(out), rec, window)
        counts = analyze(window, [row], {"demo": rec["events"]}, {"demo": ready})
        result[mode] = dict(
            **counts,
            alerts=len(rec["events"]),
            sha256=digest(out),
            seconds_replaced=rec["edit_samples"] / 16000,
            unaffected_samples=len(x) - rec["edit_samples"],
        )
        print(mode, result[mode], flush=True)
    write(ROOT / "demo-500-verified.json", result)


if __name__ == "__main__":
    main()
