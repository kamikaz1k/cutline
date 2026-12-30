"""Uninterrupted, single-stream measurement and renders for the locked primary rules."""

import argparse
import math
import runpy
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..bird_edit import Editor
from ..bird_listen import render
from ..recovery.continuous import audio, report
from ..recovery.grading import pending
from ..recovery.live import distribution
from .artifacts import LOCK, locked
from .policy import Gate
from .predict import TAPS, load, load_head
from .realtime import Detector, batch_events
from .shared import BUDGETS, ROOT, digest, publish, read, write

DEST = ROOT / "continuous"


def rules():
    groups = defaultdict(dict)
    for cfg in locked()["settings"]:
        if cfg["tier"] == "primary" and cfg["name"].startswith("tuned"):
            groups[cfg["name"]][cfg["ms"]] = cfg
    assert sorted(ms for group in groups.values() for ms in group) == list(BUDGETS)
    return dict(groups)


def sources():
    return {
        str(p): digest(p)
        for p in (
            LOCK,
            Path(__file__),
            Path("detection/nemotune/realtime.py"),
            Path("detection/live.py"),
            Path("detection/direct.py"),
            Path("detection/bird_edit.py"),
            Path("detection/recovery/continuous.py"),
        )
    }


def frames(pcm):
    n = 1 + math.ceil((len(pcm) + 48000 - 320) / 1280)
    samples = np.pad(pcm.astype("f") / 32768, (0, 320 + (n - 1) * 1280 - len(pcm)))
    yield samples[:320]
    yield from samples[320:].reshape(n - 1, 1280)


def warmed(name, settings, rest=0.0):
    import mlx.core as mx

    from ..fast import CachedEncoder

    net = load(name)
    fast = CachedEncoder(net, intermediate_layers=TAPS[:-1])
    head = load_head(name)
    params = {k: np.asarray(v) for k, v in head.items()}
    mx.set_cache_limit(128 * 2**20)
    warm = Detector(net, fast, params, settings)
    for j in range(59):
        warm.push(np.zeros(320 if j == 0 else 1280, "f"))
        if rest:
            time.sleep(rest)
    del warm
    return Detector(net, fast, params, settings), head


def capture(source, name, settings, rest, ordinal, total):
    import mlx.core as mx

    from ..bird_batch import logits, margins

    ref, pcm = audio(source)
    path = DEST / f"{source}-{name}.npz"
    stamp = {"source": source, "name": name, "pcm": ref["pcmSha256"], "files": sources()}
    if path.with_suffix(".json").exists():
        stored = read(path.with_suffix(".json"))
        assert stored["stamp"] == stamp and stored["trace"] == digest(path)
        print("Reusing", source, name, flush=True)
        return
    detector, head = warmed(name, settings, rest)
    n = 1 + math.ceil((len(pcm) + 48000 - 320) / 1280)
    times = np.empty(n)
    z = np.empty((n, 15, 5), "f")
    logs = {ms: [] for ms in settings}
    prefix = []
    for j, block in enumerate(frames(pcm)):
        tic = time.perf_counter_ns()
        score, alerts, feature = detector.push(block)
        times[j] = (time.perf_counter_ns() - tic) / 1e6
        z[j] = score
        if j < 256:
            prefix.append(feature)
        for ms, alert in alerts.items():
            if alert is not None:
                logs[ms].append(alert)
        if (j + 1) % 250 == 0 or j + 1 in (1, n):
            print(
                source,
                name,
                j + 1,
                n,
                "updates. Mean service",
                round(times[: j + 1].mean(), 2),
                "ms",
                flush=True,
            )
            publish(
                stream_mix=int(source == "mix"),
                stream_done=j + 1,
                stream_total=n,
                stream_index=ordinal,
                stream_models=total,
            )
        if rest:
            time.sleep(rest)
    assert j + 1 == n and np.isfinite(z).all() and np.all(times > 0)
    # Independent batch head on the same causal features. Test every gate on the whole stream.
    expected = np.asarray(margins(logits(head, mx.array(np.stack(prefix)[None]))))[0]
    delta = float(np.max(np.abs(expected - z[: len(prefix)])))
    assert delta < 0.001, delta
    for ms, cfg in settings.items():
        assert logs[ms] == batch_events(z, cfg)
    np.savez(path, times=times, scores=z)
    write(
        path.with_suffix(".json"),
        {
            "stamp": stamp,
            "trace": digest(path),
            "prefix": len(prefix),
            "error": delta,
            "events": logs,
            "rest": rest,
        },
    )


def verify_editor(pcm, ms, cfg, z, times, alerts, cuts):
    """Recreate playback without later decisions and compare every PCM sample with the scored edits."""
    import hashlib

    expected = pcm.copy()
    for a, b in cuts:
        expected[16 * a : 16 * b] = 0
    output = hashlib.sha256()
    editor = Editor(output.update, ms, cfg["extension"])
    by_clock = {e[1]: e for e in alerts}
    assert len(alerts) == len(by_clock)
    pos = 0
    for j, (m, cost) in enumerate(zip(z, times, strict=True)):
        clock = 20 + 80 * j
        stop = clock * 16
        editor.push(pcm[pos:stop].tobytes(), clock, by_clock.get(clock), m, round(cost * 1e6))
        pos = stop
    editor.finish()
    assert editor.sent == len(pcm) and editor.peak_bytes <= (ms + 80) * 32
    assert output.digest() == hashlib.sha256(expected).digest()
    return {"pcm": output.hexdigest(), "peakBufferMS": editor.peak_bytes / 32}


def grade(source):
    ref, pcm = audio(source)
    output = {
        "source": ref["pcmSha256"],
        "samples": len(pcm),
        "lock": digest(LOCK),
        "processing": {},
        "results": {},
        "variants": {"matched": {}, "strict": {}},
    }
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    for name, settings in rules().items():
        path = DEST / f"{source}-{name}.npz"
        receipt = read(path.with_suffix(".json"))
        assert receipt["stamp"] == {
            "source": source,
            "name": name,
            "pcm": output["source"],
            "files": sources(),
        }
        assert digest(path) == receipt["trace"]
        with np.load(path, allow_pickle=False) as f:
            z, times = f["scores"], f["times"]
        waits = pending(times, [len(times)])
        assert len(z) == len(times) and min(waits - times) > -1e-6
        output["processing"][name] = {
            "evidence": digest(path.with_suffix(".json")),
            "service": distribution(times),
            "wait": distribution(waits),
            "maxWait": float(waits.max()),
            "slow": int((times > 80).sum()),
            "over80": int((waits > 80).sum()),
            "over250": int((waits > 250).sum()),
            "headError": receipt["error"],
            "rest": receipt["rest"],
        }
        for cfg in locked()["settings"]:
            if cfg["name"] != name or cfg["tier"] == "adaptive":
                continue
            ms, tier = cfg["ms"], cfg["tier"]
            if tier == "primary":
                assert settings[ms] == cfg
                alerts = receipt["events"][str(ms)]
                bucket = output["results"]
                stem = "tuned"
            else:
                # Replay the other development presets against the exact same head
                # outputs and service times. No extra classifier training or timing.
                gate = Gate(cfg)
                alerts = [event for j, m in enumerate(z) if (event := gate.step(m, 20 + j * 80))]
                bucket = output["variants"][tier]
                stem = "tuned-" + tier
            assert batch_events(z, cfg) == alerts
            result = bucket[ms] = {"name": name}
            for k, delay in (
                ("measured", waits),
                ("common", np.full(len(times), 8.0)),
                ("noQueue", times),
            ):
                s = report(ref, cfg, alerts, z, delay, ms, scorer)
                if k == "measured":
                    s.update(verify_editor(pcm, ms, cfg, z, times, alerts, s["cuts"]))
                    if source == "mix":
                        s["audio"] = render(DEST / f"{stem}-{ms}.wav", pcm, s["cuts"])
                result[k] = s
            print(
                source,
                ms,
                name,
                tier,
                {k: result["measured"][k] for k in ("accepted", "open", "controlMS")},
                flush=True,
            )
    assert all(
        sorted(b) == list(BUDGETS) for b in [output["results"], *output["variants"].values()]
    )
    for ms in BUDGETS:
        choices = [
            c
            for c in locked()["settings"]
            if c["ms"] == ms
            and c["name"].startswith("tuned")
            and c["tier"] in ("adaptive", "matched")
        ]
        assert len(choices) == 2 and choices[0] | {"tier": "adaptive"} == choices[1] | {
            "tier": "adaptive"
        }
    write(DEST / f"{source}-scores.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("mix", "test", "all"))
    parser.add_argument(
        "--rest",
        type=float,
        default=0.025,
        help="Optional pause outside the service timer, in seconds",
    )
    parser.add_argument("--grade-only", action="store_true")
    args = parser.parse_args()
    if args.rest < 0:
        parser.error("Expected a nonnegative pause")
    DEST.mkdir(exist_ok=True)
    groups = rules()
    for source in ("mix", "test") if args.source == "all" else [args.source]:
        if not args.grade_only:
            for j, (name, settings) in enumerate(groups.items(), 1):
                capture(source, name, settings, args.rest, j, len(groups))
        grade(source)


if __name__ == "__main__":
    main()
