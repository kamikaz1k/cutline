"""Measure the same 91 streaming clips used by the earlier Mac implementations."""

import argparse
from pathlib import Path

import numpy as np

from ..cadence.artifacts import LOCK
from ..cadence.artifacts import locked as rapid_locked
from ..cadence.score import queued
from ..earlybird_corpus import pcm
from ..recovery.live import distribution
from ..student.playlists import FRESH
from ..student.shared import BUDGETS
from ..tokens import steps
from .common import ROOT, publish, read, sha, write
from .evaluate import locked, lockfile
from .package import TAGS
from .predict import standalone
from .validate import path, read_verified

DEST = ROOT / "w4/profile"
GROUPS = ("held", "other")


def playlist():
    data = [
        row for k in GROUPS for row in read(FRESH / (k + ".json")) if not row["shift"]
    ]
    assert len(data) == len({r["id"] for r in data}) == 91
    assert sum(r["samples"] for r in data) == round(431.42 * 16000)
    assert sum(4 * steps(r["samples"]) for r in data) == 25216
    return data


def previous():
    audio = sum(r["samples"] for r in playlist()) / 16000
    rows = []
    for name, key in (("Original", "staged"), ("Tuned 20 ms", "rapid")):
        archived = [
            read(FRESH / "grades" / f"{key}-{tag}-500-app.json") for tag in GROUPS
        ]
        assert [c["id"] for item in archived for c in item["clips"]] == [
            r["id"] for r in playlist()
        ]
        assert abs(3600 * sum(q["stats"]["hours"] for q in archived) - audio) < 1e-6
        active = sum(q["stats"]["seconds"] for q in archived)
        packets = sum(q["stats"]["packets"] for q in archived)
        rows.append([name, "Swift", 80, packets, active, audio / active])
    for title, stem in (
        ("Earlybird", "direct-500"),
        ("Earlybird E02", "original-4-500"),
    ):
        data = read(FRESH / f"serial-{stem}.json")
        t = data["timing"]
        assert data["ms"] == 500 and abs(t["audio"] - audio) < 1e-6
        rows.append(
            [
                title,
                "MLX",
                data["hop"],
                t["packets"],
                t["seconds"],
                t["speed"],
            ]
        )
    return rows


def targets():
    doc = locked()["selected"]
    tags = [
        t
        for t in TAGS
        if t == doc["one_model"]
        or any(c["name"] == t and c["tier"] == "primary" for c in doc["per_depth"])
    ]
    return ["teacher", *tags, *[t + "-half" for t in tags if t.startswith("d06-")]]


def inputs(tag):
    files = [
        Path(__file__),
        Path("docs/DEPTH_RUNTIME.md"),
        lockfile(),
        LOCK,
        Path("detection/depth/stream.py"),
        Path("detection/cadence/realtime.py"),
        Path("detection/fast.py"),
    ]
    files.extend(FRESH / (k + ".json") for k in GROUPS)
    if tag != "teacher":
        files.append(standalone(tag).with_suffix(".json"))
        files.extend(path(tag, k, True) for k in GROUPS)
        files.extend(path(tag, k) for k in GROUPS)
        files.extend(
            Path(p)
            for p in (
                "detection/depth/validate.py",
                "detection/cadence/policy.py",
                "detection/nemotune/policy.py",
            )
        )
    return {str(f): sha(f) for f in files}


def metrics(costs, lengths, seconds):
    assert costs.ndim == 1 and len(costs) == sum(lengths)
    assert np.all(costs > 0) and seconds > 0
    ms = costs / 1e6
    waits = queued(ms, lengths)
    return {
        "audio": seconds,
        "active": float(ms.sum() / 1000),
        "speed": float(1000 * seconds / ms.sum()),
        "step": distribution(ms),
        "over": int(np.sum(ms > 20)),
        "wait": distribution(waits),
        "peak_wait": float(waits.max()),
    }


def verify(tag):
    info = read(DEST / (tag + ".json"))
    file = DEST / (tag + ".npz")
    assert info["inputs"] == inputs(tag) and info["trace"] == sha(file)
    data = playlist()
    with np.load(file, allow_pickle=False) as f:
        assert np.array_equal(f["lengths"], [4 * steps(r["samples"]) for r in data])
        assert (
            metrics(f["costs"], f["lengths"], sum(r["samples"] for r in data) / 16000)
            == info["timing"]
        )
    return info


def setup(tag):
    from .stream import OriginalDSP, detector, primary

    if tag != "teacher":
        return detector(standalone(tag), primary(tag.removesuffix("-half")))
    from ..cadence.predict import load

    rules = {
        r["ms"]: r
        for r in rapid_locked()["settings"]
        if r["tier"] == "primary" and r["hop"] == 20
    }
    assert {r["name"] for r in rules.values()} == {"step8"}
    net, weights = load("step8")
    return OriginalDSP(net), {k: np.asarray(v) for k, v in weights.items()}, rules


def first_difference(raw_batch, raw_live, rule, archived_batch, archived_live):
    """Trace the first unequal trigger, using the fixed primary decision process."""
    from ..cadence.realtime import batch_events
    from ..nemotune.policy import values

    assert raw_batch.shape == raw_live.shape
    first = min(set(archived_batch) ^ set(archived_live), key=lambda x: (x[1], x[0]))
    c, t = first
    assert t % 20 == 0 and t > 0
    step = t // 20 - 1

    def entry(z, expected):
        events = [tuple(event) for event in batch_events(z, rule)]
        score, label = values(z, np.array([0]), rule)
        return {
            "matches_saved": events == expected,
            "score": float(score[step]),
            "winner": int(label[step]),
            "fired": first in events,
        }

    return {
        "time": t,
        "label": c,
        "threshold": rule["threshold"],
        "batch": entry(raw_batch, archived_batch),
        "live": entry(raw_live, archived_live),
    }


def probe(tag, engine, live_scores):
    """After timing, trace the score for each batch vs streaming discrepancy."""
    import mlx.core as mx

    from .validate import source_chunks

    dsp, weights, settings = engine
    params = {k: mx.array(v) for k, v in weights.items()}
    records = []
    for group in GROUPS:
        saved = {r["id"]: r for r in read_verified(tag, group, True)}
        needed = {}
        for idx, r in enumerate(read_verified(tag, group)):
            if r["shift"]:
                continue
            other = saved[r["id"]]
            for ms in BUDGETS:
                key = f"{ms}-primary"
                a, b = [
                    [(e["label"], e["time"]) for e in item["events"][key]]
                    for item in (r, other)
                ]
                if a != b:
                    needed.setdefault(idx, []).append((r["id"], ms, a, b))
        if not needed:
            continue
        for idx, z in source_chunks(dsp.net, params, group, rest=0.06):
            for clip, ms, a, b in needed.pop(idx, []):
                records.append(
                    {
                        "group": group,
                        "ordinal": 1 + list(saved).index(clip),
                        "ms": ms,
                        **first_difference(z, live_scores[clip], settings[ms], a, b),
                    }
                )
            if not needed:
                break
        assert not needed
    return records


def measure(tag):
    from .stream import capture, warm

    assert tag in targets()
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / (tag + ".json")
    if out.is_file():
        return verify(tag)
    source = inputs(tag)
    data = playlist()
    old = (
        [r for k in GROUPS for r in read_verified(tag, k, True)]
        if tag != "teacher"
        else None
    )
    if old is not None:
        assert [(r["id"], r["samples"]) for r in old] == [
            (r["id"], r["samples"]) for r in data
        ]
    engine = setup(tag)
    assert set(engine[2]) == set(BUDGETS)
    warm(engine)
    costs = []
    live_scores = {}
    changed = {str(m): 0 for m in BUDGETS}
    for j, r in enumerate(data):
        x = pcm(r)
        audio = np.pad(x, (0, steps(len(x)) * 1280 - len(x))).reshape(-1, 320)
        z, events, times, _ = capture(engine, audio, check=0, rest=0.015)
        costs.append(times)
        if old is not None:
            live_scores[r["id"]] = z
            for ms in BUDGETS:
                expected = [
                    [e["label"], e["time"]] for e in old[j]["events"][f"{ms}-primary"]
                ]
                changed[str(ms)] += events[ms] != expected
        if (j + 1) % 10 == 0 or j + 1 == len(data):
            publish(profile_clips=j + 1)
            print("Runtime", tag, j + 1, len(data), flush=True)
    elapsed = np.concatenate(costs)
    lengths = np.array([len(v) for v in costs])
    file = out.with_suffix(".npz")
    np.savez(file, costs=elapsed, lengths=lengths)
    timing = metrics(elapsed, lengths, sum(r["samples"] for r in data) / 16000)
    checks = probe(tag, engine, live_scores) if old is not None else []
    assert inputs(tag) == source
    write(
        out,
        {
            "inputs": source,
            "trace": sha(file),
            "timing": timing,
            "alert_changes": changed if old is not None else None,
            "differences": checks,
        },
    )
    print(tag, round(timing["speed"], 3), "times playback", changed, flush=True)
    return verify(tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    a = p.parse_args()
    measure(a.tag)
