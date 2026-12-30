"""Select only from development clips. Keep all per-checkpoint candidates for audit."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..cadence.calibrate import ALPHA, ORDER, PENALTY, serial_check
from ..cadence.policy import CAPS as PREVIOUS
from ..cadence.policy import cutoffs, fire, predict
from ..cadence.score import Playback, scenario
from ..nemotune.calibration import rank
from ..nemotune.policy import MODES, combine, views
from ..recovery.decision import reduce_scores, smooth
from ..recovery.grading import adaptive
from ..student.shared import BUDGETS
from . import DEPTHS
from .common import CAD, ROOT, publish, read, sha, write
from .controls import CONTROL
from .package import TAGS, depth, path
from .predict import folder, scores, signature

TIERS = ("primary", "strict", "guard")
GUARD = {100: (7, 1), 250: (8, 2), 500: (7, 3)}
CAPS = {
    ms: {
        "primary": PREVIOUS[ms]["primary"],
        "strict": PREVIOUS[ms]["strict"],
        "guard": GUARD[ms],
    }
    for ms in BUDGETS
}
PROTOCOL = Path("docs/DEPTH_PROTOCOL.md")
TIMING = Path("docs/DEPTH_TIMING.md")


def programs():
    deps = [
        "depth/__init__",
        "depth/common",
        "depth/fit",
        "depth/package",
        "depth/controls",
        "depth/predict",
        "depth/calibrate",
        "cadence/task",
        "cadence/policy",
        "cadence/score",
        "cadence/calibrate",
        "cadence/predict",
        "cadence/front",
        "cadence/online",
        "nemotune/calibration",
        "nemotune/precision",
        "nemotune/policy",
        "nemotune/predict",
        "recovery/decision",
        "recovery/observations",
        "recovery/grading",
        "recovery/budget",
        "bird_data",
        "bird_end",
        "score",
        "tokens",
        "compress",
    ]
    anchors = [PROTOCOL, TIMING, CONTROL, CAD / "dev/index.json"]
    return {
        str(p): sha(p)
        for p in anchors + [Path("detection") / (name + ".py") for name in deps]
    }


def sweep(name, d, progress):
    assert (
        d.split == "dev"
        and d.hop == 20
        and len(d.rows) == 9196
        and sum(map(len, d.words.values())) == 764
    )
    marks = views(d.m)
    waits = scenario(d.lens // 4)
    controls = [np.flatnonzero(d.kind[d.owners] == i) for i in (0, 1)]
    limits = [{v[i] for m in CAPS.values() for v in m.values()} for i in (0, 1)]
    ends = {ms: (240, adaptive(ms)["extension"]) for ms in BUDGETS}
    rows = []
    for mode in ORDER:
        raw = combine(d.m, marks, mode)
        for alpha in ALPHA:
            mat = smooth(raw, d.off, alpha)
            for penalty in PENALTY:
                v = mat.copy()
                v[:, 1] -= penalty
                values, labels = reduce_scores(v)
                ordinary, similar = (
                    cutoffs(values, labels, d, controls[j], limits[j]) for j in (0, 1)
                )
                memo = {}
                for ms in BUDGETS:
                    if mode not in MODES[ms]:
                        continue
                    for tier, (a, b) in CAPS[ms].items():
                        threshold = max(ordinary[a], similar[b])
                        if threshold not in memo:
                            memo[threshold] = fire(values, labels, d, threshold)
                        for extension in ends[ms]:
                            stats = d.playback(
                                memo[threshold], ms, extension, waits=waits, grid=10
                            )["stats"]
                            assert (
                                stats["ordinary"] <= a
                                and stats["confusable"] <= b
                                and stats["n"] == 764
                            )
                            rows.append(
                                {
                                    "name": name,
                                    "hop": 20,
                                    "ms": ms,
                                    "mode": mode,
                                    "smooth": alpha,
                                    "penalty": penalty,
                                    "tier": tier,
                                    "threshold": threshold,
                                    "extension": extension,
                                    "dev": stats,
                                }
                            )
        progress(mode, len(rows))
    assert (
        len(rows)
        == sum(len(m) for m in MODES.values())
        * len(TIERS)
        * len(ALPHA)
        * len(PENALTY)
        * 2
        == 540
    )
    return rows


def best_each(rows):
    return [
        max((r for r in rows if r["ms"] == ms and r["tier"] == tier), key=rank)
        for ms in BUDGETS
        for tier in TIERS
    ]


def hash_for(name, bits=4):
    done = folder("dev", name, bits) / "complete.json"
    assert read(done)["source"] == signature(name, "dev", bits)
    return {
        "code": programs(),
        "dev": sha(done),
        "model": sha(path(name, bits).with_suffix(".json")),
    }


def file_for(name, bits=4):
    return ROOT / f"w{bits}" / "calibration" / (name + ".json")


def fit(name, bits=4):
    file = file_for(name, bits)
    mark = hash_for(name, bits)
    if file.exists():
        assert read(file)["signature"] == mark
        return
    assert not (ROOT / f"w{bits}" / "selection.json").exists()
    begin = time.monotonic()
    d = Playback("dev", scores("dev", name, bits), 20)
    ready = sum(file_for(t, bits).exists() for t in TAGS)

    def progress(mode, count):
        print(
            name,
            mode,
            count,
            "settings",
            round(time.monotonic() - begin, 1),
            "s",
            flush=True,
        )
        if bits == 4:
            publish(
                calibrating=1,
                checks=len(TAGS) * len(ORDER),
                checked=ready * len(ORDER) + ORDER.index(mode) + 1,
            )

    rows = sweep(name, d, progress)
    nominal = scenario(d.lens // 4)
    best = best_each(rows)
    for cfg in best:
        events = predict(d, cfg)
        serial_check(d, cfg, events)
        stats = d.playback(events, cfg["ms"], cfg["extension"], nominal, grid=10)[
            "stats"
        ]
        assert stats == cfg["dev"]
        print(
            "dev",
            name,
            cfg["ms"],
            cfg["tier"],
            *(stats[k] for k in ("accepted", "ordinary", "confusable")),
            flush=True,
        )
    assert mark == hash_for(name, bits)
    write(
        file,
        {
            "signature": mark,
            "rows": rows,
            "settings": best,
            "seconds": time.monotonic() - begin,
        },
    )
    if bits == 4:
        publish(calibrated=ready + 1)


def choose(all_configs, tags):
    selected = []
    preferred = {}
    fixed = {}
    assert all(depth(k) in DEPTHS for k in tags)
    for n in DEPTHS:
        candidates = [c for c in all_configs if depth(c["name"]) == n]
        if candidates:
            selected.extend(best_each(candidates))
    for ms in BUDGETS:
        choices = [v for v in selected if v["ms"] == ms and v["tier"] == "primary"]
        preferred[str(ms)] = max(choices, key=lambda v: (rank(v), -depth(v["name"])))[
            "name"
        ]
    for tag in tags:
        group = [r for r in all_configs if r["name"] == tag and r["tier"] == "primary"]
        assert len(group) == 3
        fixed[tag] = sum(rank(r)[0] for r in group)
    return {
        "per_depth": selected,
        "preferred": preferred,
        "one_model": max(fixed, key=lambda t: (fixed[t], -depth(t))),
    }


def smoke():
    from ..cadence.predict import predictions

    d = Playback("dev", predictions("dev", "step8"), 20)
    start = time.monotonic()
    rows = sweep(
        "step8",
        d,
        lambda mode, num: print(
            mode, num, round(time.monotonic() - start, 2), flush=True
        ),
    )
    for cfg in best_each(rows):
        alerts = predict(d, cfg)
        serial_check(d, cfg, alerts)
        print(
            cfg["ms"],
            cfg["tier"],
            cfg["dev"]["accepted"],
            cfg["dev"]["ordinary"],
            cfg["dev"]["confusable"],
        )
    assert len(rows) == 540
    write(
        ROOT / "preflight/prior-dev.json",
        {"rows": rows, "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--bits", type=int, choices=(4, 16), default=4)
    args = parser.parse_args()
    if args.tags == ["smoke"]:
        smoke()
    else:
        for tag in args.tags or TAGS:
            assert tag in TAGS
            fit(tag, args.bits)
