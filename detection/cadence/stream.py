"""Single uninterrupted inference. The only per-step input is 20 ms of PCM."""

import argparse
import hashlib
import math
import runpy
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..bird_edit import Editor
from ..bird_end import active_trace, endpoint, exposure, merged
from ..nemotune.editor import HalfBlockEditor
from ..nemotune.precision import start_ms
from ..recovery.continuous import audio
from ..recovery.live import distribution
from .artifacts import LOCK, locked
from .paths import BUDGETS, ROOT, digest, publish, read, write
from .predict import hidden, load, margins
from .realtime import DSP, Detector, batch_events
from .score import queued

DEST = ROOT / "continuous"


def rules():
    groups = defaultdict(dict)
    for c in locked()["settings"]:
        if c["hop"] != 20:
            continue
        groups[c["name"]][(c["ms"], c["tier"])] = c
    assert sum(map(len, groups.values())) == len(BUDGETS) * 3
    return groups


def sources():
    files = [LOCK, Path(__file__), Path(__file__).with_name("realtime.py")]
    files += [
        Path("detection") / p
        for p in ("nemotune/editor.py", "bird_edit.py", "direct.py", "recovery/continuous.py")
    ]
    return {str(p): digest(p) for p in files}


def samples(pcm):
    n = math.ceil((len(pcm) + 48000) / 1280) * 4
    return np.pad(pcm.astype("f") / 32768, (0, n * 320 - len(pcm))).reshape(n, 320)


def warm(name, settings, rest):
    import mlx.core as mx

    net, weights = load(name)
    dsp = DSP(net)
    params = {k: np.asarray(v) for k, v in weights.items()}
    mx.set_cache_limit(160 * 2**20)
    prior = Detector(dsp, params, settings)
    for _ in range(72):
        prior.push(np.zeros(320, "f"))
        if rest:
            time.sleep(rest)
    del prior
    return Detector(dsp, params, settings), net, weights


def parity(net, params, z, prefix):
    import mlx.core as mx

    fast = np.stack([r[0] for r in prefix])
    slow = np.stack([r[1] for r in prefix[::4]])
    x = mx.array(np.stack([r[2] for r in prefix])[None])
    expected = np.asarray(margins(params, mx.array(fast[None]), mx.array(slow[None])))[0]
    err = float(np.max(np.abs(z[: len(prefix)] - expected)))
    assert err < 0.001, err
    af, ac = hidden(net, x)

    def diff(a, b):
        a = np.asarray(a[0]).astype("f")
        return float(np.linalg.norm(a - b) / np.linalg.norm(a))

    diffs = {"headMax": err, "fastRelative": diff(af, fast), "slowRelative": diff(ac, slow)}
    assert max(diffs.values()) < 0.025, diffs
    return diffs


def capture(source, name, settings, rest, index, count):
    ref, pcm = audio(source)
    path = DEST / f"{source}-{name}.npz"
    stamp = {"name": name, "source": source, "pcm": ref["pcmSha256"], "files": sources()}
    if path.with_suffix(".json").is_file():
        rec = read(path.with_suffix(".json"))
        assert rec["stamp"] == stamp and rec["trace"] == digest(path)
        return
    # Run at most one gate per delay in the measured path. All variants share these scores.
    live = {}
    for ms in BUDGETS:
        for tier in ("primary", "strict", "matched"):
            if (ms, tier) in settings:
                live[ms] = settings[ms, tier]
                break
    detector, net, weights = warm(name, live, rest)
    frames = samples(pcm)
    n = len(frames)
    z = np.empty((n, 15, 5), "f")
    svc = np.empty(n, dtype=np.int64)
    logs = {ms: [] for ms in live}
    prefix = []
    t0 = time.monotonic()
    for j, block in enumerate(frames):
        tic = time.perf_counter_ns()
        score, alerts, evidence = detector.push(block, debug=j < 256)
        svc[j] = time.perf_counter_ns() - tic
        z[j] = score
        if j < 256:
            prefix.append(evidence)
        for ms, alert in alerts.items():
            if alert:
                logs[ms].append(alert)
        if (j + 1) % 640 == 0 or j + 1 in (1, n):
            publish(
                stream_done=index * n + j + 1,
                stream_total=count * n,
                stream_mix=int(source == "mix"),
                stream_models=count,
                stream_ms=float(svc[: j + 1].mean() / 1e6),
            )
            if (j + 1) % 3200 == 0 or j + 1 in (1, n):
                print(
                    source,
                    name,
                    j + 1,
                    n,
                    "updates",
                    round(svc[: j + 1].mean() / 1e6, 2),
                    "ms service",
                    round(time.monotonic() - t0, 1),
                    "s",
                    flush=True,
                )
        if rest:
            time.sleep(rest)
    assert (svc > 0).all() and np.isfinite(z).all()
    check = parity(net, weights, z, prefix)
    for ms, c in live.items():
        assert logs[ms] == batch_events(z, c)
    np.savez(path, scores=z, serviceNS=svc)
    write(
        path.with_suffix(".json"),
        {
            "stamp": stamp,
            "trace": digest(path),
            "check": check,
            "live": {str(ms): c["tier"] for ms, c in live.items()},
            "events": logs,
            "rest": rest,
        },
    )


def render(pcm, ms, cfg, z, service, signals, cuts, grid):
    """Verify the physical PCM buffer, independent of the interval scoring code."""
    target = pcm.copy()
    for a, b in cuts:
        target[16 * a : 16 * b] = 0
    output = hashlib.sha256()
    editor = (HalfBlockEditor if grid == 10 else Editor)(output.update, ms, cfg["extension"])
    events = {e[1]: e for e in signals}
    assert len(events) == len(signals)
    pos = 0
    for j, (dt, m) in enumerate(zip(service, z, strict=True)):
        clock = 20 + 20 * j
        editor.push(pcm[pos : clock * 16].tobytes(), clock, events.get(clock), m, round(1e6 * dt))
        pos = clock * 16
    editor.finish()
    assert editor.sent == len(pcm) and editor.peak_bytes <= (ms + 20) * 32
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
    trail = active_trace(events, z, waits=waits, hop=20) if not isinstance(ext, int) else {}
    spans = []
    for _, t in events:
        delay = math.ceil(waits[(t - 20) // 20])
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


def save_mix(pcm, q, ms, tier, grid):
    actual = pcm.copy()
    for a, b in q["cuts"]:
        actual[16 * a : 16 * b] = 0
    assert hashlib.sha256(actual).hexdigest() == q["pcm"]
    path = DEST / f"mix-{ms}-{tier}-{grid}.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, len(pcm), "NONE", "not compressed"))
        f.writeframes(actual.tobytes())
    with wave.open(str(path), "rb") as f:
        assert f.readframes(len(pcm)) == actual.tobytes()
    q.update(wav=digest(path), file=path.name)


def grade(source):
    ref, pcm = audio(source)
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    results = {g: {ms: {} for ms in BUDGETS} for g in (20, 10)}
    processing = {}
    for name, settings in rules().items():
        path = DEST / f"{source}-{name}.npz"
        rec = read(path.with_suffix(".json"))
        assert (
            rec["stamp"]["files"] == sources()
            and rec["stamp"]["pcm"] == ref["pcmSha256"]
            and digest(path) == rec["trace"]
        )
        with np.load(path, allow_pickle=False) as f:
            z, cost = f["scores"], f["serviceNS"] / 1e6
        waits = queued(cost, [len(cost)])
        phase = np.arange(len(cost)) % 4
        processing[name] = {
            "trace": digest(path.with_suffix(".json")),
            "service": distribution(cost),
            "full": distribution(cost[phase == 0]),
            "light": distribution(cost[phase != 0]),
            "wait": distribution(waits),
            "rtf": float(cost.mean() / 20),
            "behind": int(np.sum(waits > 20)),
            "maxWait": float(max(waits)),
            "parity": rec["check"],
        }
        for (ms, tier), cfg in settings.items():
            events = batch_events(z, cfg)
            for grid in (20, 10):
                q = stats(ref, scorer, ms, cfg, events, z, waits, grid)
                q.update(render(pcm, ms, cfg, z, cost, events, q["cuts"], grid))
                if source == "mix":
                    save_mix(pcm, q, ms, tier, grid)
                results[grid][ms][tier] = q
                if grid == 10:
                    assert q["accepted"] >= results[20][ms][tier]["accepted"]
                print(
                    source,
                    grid,
                    ms,
                    tier,
                    q["accepted"],
                    q["words"],
                    q["unmatchedByTick"],
                    flush=True,
                )
    write(
        DEST / f"{source}-scores.json",
        {
            "lock": digest(LOCK),
            "source": ref["pcmSha256"],
            "samples": len(pcm),
            "processing": processing,
            "results": results,
        },
    )


def main(source, rest):
    DEST.mkdir(exist_ok=True)
    groups = rules()
    for j, (name, configs) in enumerate(groups.items()):
        capture(source, name, configs, rest, j, len(groups))
    grade(source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("mix", "test"))
    p.add_argument("--rest", type=float, default=0.006)
    a = p.parse_args()
    main(a.source, a.rest)
