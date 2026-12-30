"""Development only. Choose each setting before opening any new test scores."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..nemotune.calibration import rank
from ..nemotune.policy import MODES, combine, views
from ..recovery.decision import reduce_scores, smooth
from ..recovery.grading import adaptive
from .artifacts import LOCK, NAMES, locked
from .paths import BUDGETS, ROOT, digest, publish, read, write
from .policy import CAPS, HOPS, Gate, cutoffs, fire, predict
from .predict import folder, predictions
from .score import Playback, scenario

FOLDER = ROOT / "calibration"
ORDER = tuple(dict.fromkeys(mode for ms in BUDGETS for mode in MODES[ms]))
TOTAL = len(ORDER) * len(HOPS) * len(NAMES)
ALPHA = (0.0, 0.22)
PENALTY = (0.0, 1.0, 2.0)


def code():
    files = []
    for sub, keys in {
        "cadence": "front prepare task predict artifacts calibrate score evaluate policy online paths",
        "nemotune": "precision policy calibration evaluate",
        "recovery": "decision grading evaluate budget observations",
        "": "bird_end bird_data score tokens earlybird_corpus fast",
    }.items():
        files.extend(Path("detection") / sub / (key + ".py") for key in keys.split())
    files.extend(
        [
            Path("docs/CADENCE20_PROTOCOL.md"),
            ROOT.parent / "nemotron-finetune/results/comparison.json",
            ROOT.parent / "nemotron-finetune/results/edit-precision.json",
            ROOT.parent / "earlybird-recovery/results/comparison.json",
        ]
    )
    return {str(p): digest(p) for p in files}


def stamp(name):
    return {"code": code(), "dev": digest(folder("dev", name) / "complete.json")}


def sweep(name, d, waits, progress):
    assert d.split == "dev" and len(d.m) == len(waits)
    assert len(d.rows) == 9196 and sum(map(len, d.words.values())) == 764
    marks = views(d.m)
    controls = [np.flatnonzero(d.kind[d.owners] == i) for i in (0, 1)]
    limits = [{v[i] for m in CAPS.values() for v in m.values()} for i in (0, 1)]
    ends = {ms: (240, adaptive(ms)["extension"]) for ms in BUDGETS}
    rows = []
    for mode in ORDER:
        raw = combine(d.m, marks, mode)
        for alpha in ALPHA:
            mat = smooth(raw, d.off, alpha)
            for p in PENALTY:
                v = mat.copy()
                v[:, 1] -= p
                scores, labels = reduce_scores(v)
                ordinary, similar = (
                    cutoffs(scores, labels, d, controls[j], limits[j]) for j in (0, 1)
                )
                memo = {}
                for ms in BUDGETS:
                    if mode not in MODES[ms]:
                        continue
                    for tier, (a, b) in CAPS[ms].items():
                        th = max(ordinary[a], similar[b])
                        if th not in memo:
                            memo[th] = fire(scores, labels, d, th)
                        for ext in ends[ms]:
                            stats = d.playback(memo[th], ms, ext, waits)["stats"]
                            assert stats["ordinary"] <= a and stats["confusable"] <= b
                            rows.append(
                                {
                                    "name": name,
                                    "hop": d.hop,
                                    "ms": ms,
                                    "mode": mode,
                                    "smooth": alpha,
                                    "penalty": p,
                                    "tier": tier,
                                    "threshold": th,
                                    "extension": ext,
                                    "dev": stats,
                                }
                            )
        progress(mode, len(rows))
    return rows


def fit(names):
    if LOCK.exists():
        return locked()
    FOLDER.mkdir(exist_ok=True)
    start = time.monotonic()
    publish(calibrating=1, calibration_total=TOTAL)
    for name in names:
        marker = stamp(name)
        path = FOLDER / (name + ".json")
        if path.exists() and read(path)["stamp"] == marker:
            continue
        z = predictions("dev", name)
        rows = []
        for hop in HOPS:
            d = Playback("dev", z, hop)
            w = scenario(d.lens // (80 // hop))[:: hop // 20]

            def progress(mode, n, hop=hop, name=name):
                done = (
                    (NAMES.index(name) * len(HOPS) + HOPS.index(hop)) * len(ORDER)
                    + ORDER.index(mode)
                    + 1
                )
                publish(calibration=done)
                print(name, hop, mode, n, round(time.monotonic() - start, 1), flush=True)

            group = sweep(name, d, w, progress)
            rows.extend(group)
            for ms in BUDGETS:
                cfg = max((r for r in group if r["ms"] == ms and r["tier"] == "primary"), key=rank)
                print(
                    "dev",
                    name,
                    hop,
                    ms,
                    [cfg["dev"][k] for k in ("accepted", "full", "open", "ordinary", "confusable")],
                    flush=True,
                )
            del d
        assert marker == stamp(name)
        write(path, {"stamp": marker, "rows": rows})
        del z


def serial_check(d, cfg, alerts):
    # Include positive hits, controls and quiet sequences. Every clip resets all state.
    selected = set(range(4))
    for group in (0, 1, 2):
        selected.update([i for i in alerts if d.kind[i] == group][:5])
    for i in sorted(selected):
        gate = Gate(cfg)
        hits = []
        for j, frame in enumerate(d.m[d.off[i] : d.off[i] + d.lens[i]]):
            alert = gate.step(frame, 20 + d.hop * j)
            if alert:
                hits.append(alert)
        assert hits == alerts.get(i, []), (i, hits, alerts.get(i))


def seal():
    if LOCK.exists():
        return locked()
    rows = []
    files = {}
    for name in NAMES:
        path = FOLDER / (name + ".json")
        data = read(path)
        assert data["stamp"] == stamp(name)
        assert (
            len(data["rows"])
            == len(HOPS)
            * sum(len(MODES[ms]) * len(CAPS[ms]) for ms in BUDGETS)
            * len(ALPHA)
            * len(PENALTY)
            * 2
        )
        rows += data["rows"]
        files[path.name] = digest(path)
    settings = []
    for hop in HOPS:
        for ms in BUDGETS:
            for tier in CAPS[ms]:
                settings.append(
                    max(
                        (r for r in rows if (r["hop"], r["ms"], r["tier"]) == (hop, ms, tier)),
                        key=rank,
                    )
                )
    for name in NAMES:
        if not any(c["name"] == name for c in settings):
            continue
        z = predictions("dev", name)
        for hop in HOPS:
            d = Playback("dev", z, hop)
            w = scenario(d.lens // (80 // hop))[:: hop // 20]
            for cfg in settings:
                if (cfg["name"], cfg["hop"]) != (name, hop):
                    continue
                hits = predict(d, cfg)
                actual = d.playback(hits, cfg["ms"], cfg["extension"], w, check=True)["stats"]
                assert actual == cfg["dev"]
                serial_check(d, cfg, hits)
                print(
                    "selected",
                    hop,
                    cfg["ms"],
                    cfg["tier"],
                    name,
                    actual["accepted"],
                    actual["ordinary"],
                    actual["confusable"],
                    flush=True,
                )
            del d
        del z
    record = {
        "run": digest(ROOT / "run.json"),
        "code": code(),
        "trials": len(rows),
        "dev": files,
        "settings": settings,
        "sealed": time.time(),
    }
    write(LOCK, record)
    (ROOT / "selection.sha256").write_text(digest(LOCK) + "\n")
    publish(calibration=TOTAL, calibrating=0, locked=1)
    print("Sealed", digest(LOCK), flush=True)
    return locked()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if not set(args.names) <= set(NAMES):
        parser.error("Expected step8 or step12")
    if args.names or not args.seal:
        fit(args.names or NAMES)
    if args.seal:
        seal()
