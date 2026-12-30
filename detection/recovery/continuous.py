"""Supplementary uninterrupted stream and phone mix. Reuse the earlier playback ledger."""

import argparse
import hashlib
import math
import runpy
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..bird_end import active_trace, endpoint, exposure, merged, reach
from ..bird_io import digest, read
from ..bird_listen import render
from ..bird_replay import BASE, run_stream
from ..earlybird_corpus import write
from ..earlybird_stream import block_stream
from .calibrate import LOCK, locked
from .common import BUDGETS, OUT, PILOT
from .decision import apply
from .evaluate import PRIMARY, TIERS
from .grading import adaptive
from .native import Stream
from .observations import capture_stream, setup
from .predict import weights
from .spectrum import spectral

DEST = OUT / "continuous"
SERIAL = PILOT / "serial"


def audio(source):
    ref = read(BASE / (source + "-reference.json"))
    path = BASE / "test.wav" if source == "test" else Path("podcasts/App/Resources/PodcastMix.wav")
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes()) == (
            1,
            16000,
            2,
            ref["samples"],
        )
        raw = f.readframes(f.getnframes())
    assert hashlib.sha256(raw).hexdigest() == ref["pcmSha256"]
    return ref, np.frombuffer(raw, "<i2")


def capture(source):
    ref, orig = audio(source)
    target = DEST / (source + ".npz")
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.with_suffix(".json").exists():
        assert digest(target) == read(target.with_suffix(".json"))["sha"]
        return
    model = setup()
    model.warm()
    n = 1 + math.ceil((len(orig) + 48000 - 320) / 1280)
    samples = orig.astype("f") / 32768
    if source == "test":
        with np.load(SERIAL / "paced.npz", allow_pickle=False) as buf:
            old_m, svc = buf["signals"], buf["cost"]
        assert len(old_m) == n == 14504
        assert read(SERIAL / "paced.json")["pcm"] == ref["pcmSha256"]
    else:
        _, _, svc, old_m = run_stream(model, samples, n)
    stream = capture_stream(model)
    frames = block_stream(samples, n)
    x, m = stream(frames)
    delta = float(np.abs(old_m - m).max())
    assert delta < 1e-4, delta
    sound = np.concatenate([spectral(frames[i : i + 128]) for i in range(0, n, 128)])
    np.savez(target, m=m, x=x, sound=sound, svc=svc)
    write(
        target.with_suffix(".json"),
        {"sha": digest(target), "pcm": ref["pcmSha256"], "error": delta, "ticks": n},
    )
    print("Continuous", source, n, "prefixes, maximum margin difference", delta, flush=True)


def charged(svc, added):
    prior = 0.0
    waits = []
    for i, ((cost, lag), extra) in enumerate(zip(svc, added, strict=True)):
        tick = 20 + i * 80
        prior = max(tick + lag, prior) + cost + extra
        waits.append(prior - tick)
    return np.array(waits)


def report(ref, profile, signals, scores, waits, ms, scorer):
    words = [e for c in ref["clips"] for e in c["events"]]
    trace = active_trace(signals, scores, waits=waits)
    records = []
    spans = []
    for c, t in signals:
        delay = math.ceil(waits[(t - 20) // 80])
        records.append({"label": c, "heard": t, "ready": t + delay})
        stop = endpoint(t, ms, delay, trace[t], profile["extension"])
        spans.append((reach(t, ms, delay), min(math.ceil(ref["samples"] / 16), stop)))
    pairs = scorer["associate"](words, records)
    cuts = merged(spans)
    full = accepted = 0
    for i, j in pairs.items():
        word = words[i]
        a, b = spans[j]
        full += int(a <= word["a"] and b >= word["b"])
        accepted += int(a <= word.get("first", word["a"]) and b >= word["b"])
    exposed = [exposure(w["a"], w["b"], w.get("first", w["a"]), cuts) for w in words]
    controls = sum(
        scorer["overlap"](c, cuts) for c in ref["clips"] if c["kind"] in ("ordinary", "confusable")
    )
    return {
        "full": full,
        "accepted": accepted,
        "open": sum(w["playOpen"] for w in exposed),
        "pastMS": sum(w["playBeyondMS"] for w in exposed),
        "controlMS": controls,
        "outsideTargetMS": sum(b - a for a, b in cuts)
        - sum(scorer["overlap"](w, cuts) for w in words),
        "cuts": cuts,
        "words": len(words),
        "alerts": len(signals),
        "matched": len(pairs),
    }


def compare(source):
    from ..bird_presets import replay

    settings = locked()["settings"]
    ref, orig = audio(source)
    target = DEST / (source + ".npz")
    assert digest(target) == read(target.with_suffix(".json"))["sha"]
    with np.load(target, allow_pickle=False) as data:
        m, x, sound, svc = [data[k] for k in ["m", "x", "sound", "svc"]]
    d = SimpleNamespace(m=m, off=np.array([0]), owners=np.zeros(len(m), dtype=np.int32))
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")
    baseline = read(BASE / (source + "-nemotron.json"))
    assert baseline["pcmSha256"] == ref["pcmSha256"]
    budget = read(OUT / "timing.json")["extraMS"]
    paced = read(SERIAL / "paced.json")
    cache = {}
    output = {}
    words = [e for c in ref["clips"] for e in c["events"]]
    for ms in BUDGETS:
        profile = adaptive(ms)
        raw = replay(m, svc, profile)
        first = report(ref, profile, raw["signals"], m, svc.sum(axis=1), ms, scorer["ORIGINAL"])
        if source == "test":
            old = paced["profiles"][f"delay{ms}_f20"][str(ms)]["adaptive"]
            assert all(first[k] == v for k, v in old.items())
        other, _ = scorer["score"](ref, baseline["alerts"], ms)
        player = other["player"]
        heard = [exposure(w["a"], w["b"], w.get("first", w["a"]), player["cuts"]) for w in words]
        row = output[ms] = {
            "adaptive": first,
            "nemotron": {
                "full": other["matching"]["full"],
                "accepted": other["matching"]["accepted"],
                "open": int(player["missed"]),
                "controlMS": player["controlMS"],
                "cuts": player["cuts"],
                "pastMS": sum(w["playBeyondMS"] for w in heard),
                "words": len(heard),
            },
        }
        for cfg in settings:
            name = cfg["kind"] + "-" + cfg["tier"]
            if name not in TIERS or cfg["ms"] != ms:
                continue
            net = cfg["net"]
            if net not in cache:
                cache[net] = Stream.load(weights(net)).push(m, x, sound, timing=True)
            values, cost = cache[net]
            waits = charged(svc, cost.astype(np.float64) + budget)
            events = apply(d, values, cfg).get(0, [])
            stats = report(ref, profile, events, m, waits, ms, scorer["ORIGINAL"])
            row[name] = stats
            if source == "mix":
                dst = DEST / f"{name}-{ms}.wav"
                stats["audio"] = render(dst, orig, stats["cuts"])
        print(
            source,
            ms,
            {
                k: [s["accepted"], s["open"], s["controlMS"]]
                for k, s in row.items()
                if k in ["adaptive", "nemotron", PRIMARY]
            },
            flush=True,
        )
    write(
        DEST / (source + "-scores.json"),
        {"lock": digest(LOCK), "source": ref["pcmSha256"], "results": output},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["mix", "test"])
    p.add_argument("--capture", action="store_true")
    args = p.parse_args()
    if args.capture:
        capture(args.source)
    compare(args.source)
