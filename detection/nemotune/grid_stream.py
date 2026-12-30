"""Uninterrupted 10 ms playback audit on the same alert traces. No new acoustic inference."""

import argparse
import hashlib
import math
import runpy
from types import SimpleNamespace

import numpy as np

from ..bird_end import active_trace, endpoint, exposure, merged
from ..bird_presets import replay
from ..bird_replay import BASE as PAIRED
from ..recovery.continuous import DEST as PRIOR
from ..recovery.continuous import audio
from ..recovery.decision import apply
from ..recovery.grading import adaptive, pending
from ..recovery.native import Stream
from ..recovery.stream import setting
from .artifacts import LOCK, locked
from .editor import HalfBlockEditor
from .policy import REFERENCES
from .precision import start_ms
from .realtime import batch_events
from .shared import BUDGETS, digest, read, write
from .stream import DEST, sources


def render(pcm, ms, cfg, z, service, signals, cuts):
    """Verify the physical 10 ms buffer, independent of the interval scoring code."""
    target = pcm.copy()
    for a, b in cuts:
        target[16 * a : 16 * b] = 0
    output = hashlib.sha256()
    editor = HalfBlockEditor(output.update, ms, cfg["extension"])
    events = {e[1]: e for e in signals}
    assert len(events) == len(signals)
    pos = 0
    for j, (dt, m) in enumerate(zip(service, z, strict=True)):
        clock = 20 + 80 * j
        editor.push(pcm[pos : clock * 16].tobytes(), clock, events.get(clock), m, round(1e6 * dt))
        pos = clock * 16
    editor.finish()
    assert editor.sent == len(pcm) and editor.peak_bytes <= (ms + 80) * 32
    assert output.digest() == hashlib.sha256(target).digest()
    return {"pcm": output.hexdigest(), "peakBufferMS": editor.peak_bytes / 32}


def stats(ref, scorer, ms, cfg, events, z, waits, grid):
    """Use the same match as in the prior study, changing only the legal mute onset."""
    labels = [{"label": c, "heard": t} for c, t in events]
    words = [e for clip in ref["clips"] for e in clip["events"]]
    pairs = scorer["associate"](words, labels)
    # Some decisions follow a target into a gap or the next excerpt. Only
    # unmatched decisions are grouped by their input tick. Count spillover
    # separately through the actual overlap with control speech below.
    assigned = set(pairs.values())
    assert len(assigned) == len(pairs)
    unmatched = dict.fromkeys(("ordinary", "confusable", "target", "gap"), 0)
    for j, (_, tick) in enumerate(events):
        if j in assigned:
            continue
        kinds = [c["kind"] for c in ref["clips"] if c["a"] <= tick < c["b"]]
        assert len(kinds) <= 1
        unmatched[kinds[0] if kinds else "gap"] += 1
    assert sum(unmatched.values()) + len(pairs) == len(events)
    ext = cfg["extension"]
    trail = active_trace(events, z, waits=waits) if not isinstance(ext, int) else {}
    spans = []
    for _, t in events:
        delay = math.ceil(waits[(t - 20) // 80])
        right = endpoint(t, ms, delay, trail.get(t, []), ext)
        assert right % 20 == 0
        spans.append((start_ms(t, delay, ms, grid), min(math.ceil(ref["samples"] / 16), right)))
    cuts = merged(spans)
    accepted = full = 0
    for i, j in pairs.items():
        w = words[i]
        a, b = spans[j]
        accepted += int(a <= w.get("first", w["a"]) and b >= w["b"])
        full += int(a <= w["a"] and b >= w["b"])
    hearing = [exposure(w["a"], w["b"], w.get("first", w["a"]), cuts) for w in words]
    control = sum(
        scorer["overlap"](c, cuts) for c in ref["clips"] if c["kind"] in ("ordinary", "confusable")
    )
    return {
        "accepted": accepted,
        "full": full,
        "words": len(words),
        "open": sum(x["playOpen"] for x in hearing),
        "pastMS": sum(x["playBeyondMS"] for x in hearing),
        "matched": len(pairs),
        "unmatchedByTick": unmatched,
        "controlMS": control,
        "cuts": cuts,
        "alerts": len(events),
    }


def compare(ref, scorer, ms, cfg, events, z, waits, old):
    current = stats(ref, scorer, ms, cfg, events, z, waits, 20)
    for k, v in current.items():
        if k in old:
            assert old[k] == v, (ms, k)
    fine = stats(ref, scorer, ms, cfg, events, z, waits, 10)
    assert fine["accepted"] >= current["accepted"] and fine["pastMS"] <= current["pastMS"]
    return fine


def baselines(source, ref, scorer):
    sys = read(PRIOR / f"{source}-scores.json")
    alt = read(PRIOR / f"{source}-alternatives.json")
    path = PRIOR / (source + ".npz")
    record = read(path.with_suffix(".json"))
    assert ref["pcmSha256"] == record["pcm"] == sys["source"] == alt["source"]
    assert digest(path) == record["sha"] and sys["lock"] == alt["selection"]
    with np.load(path, allow_pickle=False) as f:
        m, x, cost = [f[k] for k in ("m", "x", "svc")]
    signals = replay(m, cost, adaptive(100))["signals"]
    early = compare(
        ref,
        scorer,
        100,
        adaptive(100),
        signals,
        m,
        cost.sum(axis=1),
        sys["results"]["100"]["adaptive"],
    )
    # The old Direct head saved its actual edits but not each CPU cost.
    # With positive service time, at 250 ms every alert must start no
    # earlier than t-220 on a 10 ms grid. Give it the fastest possible
    # edit and all joinable continuations to bound its coverage above.
    cfg, head = setting(250, "direct")
    y, _ = Stream.load(head).push(m, x, None, timing=False)
    data = SimpleNamespace(m=m, off=np.array([0]), owners=np.zeros(len(m), np.int32))
    alerts = apply(data, y, cfg).get(0, [])
    direct = stats(ref, scorer, 250, adaptive(250), alerts, m, np.ones(len(m)), 10)
    actual = alt["results"]["250"]["direct"]
    assert all(direct[k] == actual[k] for k in ("alerts", "matched", "words"))
    assert direct["accepted"] >= actual["accepted"] and direct["full"] >= actual["full"]
    assert direct["pastMS"] <= actual["pastMS"]
    prior = read(PAIRED / (source + "-nemotron.json"))
    assert prior["pcmSha256"] == ref["pcmSha256"]
    waits = np.zeros(len(m))
    events = []
    for r in prior["alerts"]:
        t = r["heard"]
        assert t % 80 == 20
        waits[(t - 20) // 80] = r["ready"] - t
        events.append([r["label"], t])
    old = sys["results"]["500"]["nemotron"]
    nemo = compare(ref, scorer, 500, {"extension": 240}, events, m, waits, old)
    return {
        100: {"baseline": early},
        250: {"lower": actual, "upper": direct},
        500: {"baseline": nemo},
    }


def evaluate(source):
    ref, pcm = audio(source)
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    path = DEST / f"{source}-scores.json"
    old = read(path)
    assert old["lock"] == digest(LOCK) and old["source"] == ref["pcmSha256"]
    out = {"source": digest(path), "grid": 10, "results": baselines(source, ref, scorer)}
    for name in old["processing"]:
        trace = DEST / f"{source}-{name}.npz"
        receipt = read(trace.with_suffix(".json"))
        assert receipt["stamp"]["files"] == sources() and receipt["trace"] == digest(trace)
        assert old["processing"][name]["evidence"] == digest(trace.with_suffix(".json"))
        with np.load(trace, allow_pickle=False) as f:
            z, cost = f["scores"], f["times"]
        waits = pending(cost, [len(cost)])
        for cfg in locked()["settings"]:
            tier, ms = cfg["tier"], cfg["ms"]
            if cfg["name"] != name or tier == "adaptive":
                continue
            bucket = old["results"] if tier == "primary" else old["variants"][tier]
            events = batch_events(z, cfg)
            mark = compare(ref, scorer, ms, cfg, events, z, waits, bucket[str(ms)]["measured"])
            mark.update(render(pcm, ms, cfg, z, cost, events, mark["cuts"]))
            out["results"][ms][tier] = mark
    for ms in BUDGETS:
        row = out["results"][ms]
        row["ref"] = REFERENCES[ms]
        print(
            source,
            ms,
            {k: (v["accepted"], v["open"], v["controlMS"]) for k, v in row.items() if k != "ref"},
        )
    write(DEST / f"{source}-grid.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("mix", "test"))
    evaluate(p.parse_args().source)
