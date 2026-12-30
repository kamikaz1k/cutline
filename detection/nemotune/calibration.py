"""Sweep only on development and seal every setting before the held-out replay."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..recovery.decision import bounded, reduce_scores, smooth
from ..recovery.grading import Corpus, adaptive
from .artifacts import CANDIDATES, LOCK, locked
from .policy import CAPS, MODES, combine, fire, predict, views
from .predict import path_for, predictions
from .shared import BUDGETS, ROOT, digest, publish, read, write

FOLDER = ROOT / "calibration"
DEVCOST = 16.0


def code():
    files = [
        Path("detection/nemotune") / f
        for f in (
            "task.py",
            "predict.py",
            "artifacts.py",
            "policy.py",
            "calibration.py",
            "evaluate.py",
        )
    ]
    files.extend(
        Path("detection/recovery") / f
        for f in ("decision.py", "grading.py", "evaluate.py", "budget.py")
    )
    files += [
        Path("detection/bird_end.py"),
        Path("detection/fast.py"),
        Path("docs/NEMOTRON_FINETUNE_PROTOCOL.md"),
    ]
    return {str(p): digest(p) for p in files}


def utility(s):
    return (
        s["accepted"]
        + 0.18 * s["full"]
        - 0.32 * s["open"]
        - s["pastMS"] / 720
        - s["extraMS"] / 2800
        - (s["ordinaryMS"] + s["confusableMS"]) / 1900
        - 0.65 * s["unmatched"]
    )


def rank(cfg):
    s = cfg["dev"]
    return (utility(s), s["accepted"], -s["open"], -s["ordinary"], -s["confusable"], -s["extraMS"])


def bound(values, classes, corpus, group, limits):
    # Find a sufficiently long prefix of high scores, then apply the exact
    # class/clip cooldown during threshold search. Never trim a possible hit.
    idx = np.flatnonzero(corpus.kind[corpus.owners] == group)
    assert len(idx) > max(limits)
    n = min(len(idx), 1024)
    while True:
        selected = idx[np.argpartition(-values[idx], n - 1)[:n]]
        v = values[selected]
        out = {
            l: bounded(v, classes[selected], selected, corpus.owners, corpus.kind, l, group)
            for l in sorted(limits)
        }
        if min(out.values()) > v.min():
            return out
        if n == len(idx):
            raise ValueError("Insufficient control events")
        n = min(len(idx), 2 * n)


def sweep(d, name, progress):
    assert d.split == "dev"
    out = FOLDER / (name + ".json")
    marker = path_for("dev", "frozen" if name.startswith("frozen") else name) / "complete.json"
    stamp = {"code": code(), "file": digest(marker)}
    if out.is_file():
        data = read(out)
        if stamp == data["stamp"]:
            return data["rows"]
    if LOCK.exists():
        raise ValueError("Development selection is sealed")
    z = predictions("dev", name)
    assert len(d.m) == len(z)
    # The trained detector's own activity head drives any adaptive extension.
    d.m = z
    marks = views(z)
    rows = []
    for ms in BUDGETS:
        caps = CAPS[ms]
        extension = adaptive(ms)["extension"]
        for mode in MODES[ms]:
            raw = combine(z, marks, mode)
            for alpha in (0.0, 0.22):
                mat = smooth(raw, d.off, alpha)
                for p in (0.0, 1.0, 2.0):
                    mod = mat.copy()
                    mod[:, 1] -= p
                    values, classes = reduce_scores(mod)
                    std = bound(values, classes, d, 0, {a for a, b in caps.values()})
                    like = bound(values, classes, d, 1, {b for a, b in caps.values()})
                    memo = {}
                    for tier, (a, b) in caps.items():
                        th = max(std[a], like[b])
                        if th not in memo:
                            hits = fire(values, classes, d.owners, d.off, th)
                            memo[th] = [
                                (ext, d.playback(hits, ms, ext, DEVCOST)["stats"])
                                for ext in (240, extension)
                            ]
                        for ext, stats in memo[th]:
                            assert stats["ordinary"] <= a and stats["confusable"] <= b
                            rows.append(
                                {
                                    "name": name,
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
            progress(ms, mode, len(rows))
    write(out, {"stamp": stamp, "rows": rows})
    return rows


def fit(names):
    if LOCK.is_file():
        return locked()
    FOLDER.mkdir(exist_ok=True)
    d = Corpus("dev")
    started = time.monotonic()
    total = sum(len(v) for v in MODES.values()) * len(CANDIDATES)
    publish(calibrating=1, calibration_total=total)
    for name in names:

        def progress(ms, mode, n, name=name):
            by = (
                sum(len(MODES[delay]) for delay in BUDGETS if delay < ms)
                + MODES[ms].index(mode)
                + 1
            )
            publish(calibration=CANDIDATES.index(name) * 15 + by)
            print(name, ms, mode, n, round(time.monotonic() - started, 1), flush=True)

        rows = sweep(d, name, progress)
        for ms in BUDGETS:
            cfg = max((r for r in rows if r["tier"] == "primary" and r["ms"] == ms), key=rank)
            print(
                "dev",
                name,
                ms,
                [cfg["dev"][k] for k in ("accepted", "full", "open", "ordinary", "confusable")],
                flush=True,
            )


def seal():
    if LOCK.exists():
        return locked()
    all_rows = []
    files = {}
    for name in CANDIDATES:
        path = FOLDER / (name + ".json")
        data = read(path)
        marker = path_for("dev", "frozen" if name.startswith("frozen") else name) / "complete.json"
        assert data["stamp"] == {"code": code(), "file": digest(marker)}
        assert len(data["rows"]) == 720
        all_rows += data["rows"]
        files[path.name] = digest(path)
    settings = []
    for family in ("frozen", "tuned"):
        for ms in BUDGETS:
            for tier in CAPS[ms]:
                candidates = [
                    r
                    for r in all_rows
                    if r["name"].startswith(family) and r["ms"] == ms and r["tier"] == tier
                ]
                cfg = max(candidates, key=rank)
                settings.append(cfg)
    d = Corpus("dev")
    for name in CANDIDATES:
        d.m = predictions("dev", name)
        for c in settings:
            if c["name"] != name:
                continue
            alerts = predict(d.m, d.off, d.owners, c)
            actual = d.playback(alerts, c["ms"], c["extension"], DEVCOST, check=True)["stats"]
            assert actual == c["dev"]
    record = {
        "code": code(),
        "worker": digest(ROOT / "run.json"),
        "trials": len(all_rows),
        "dev": files,
        "settings": settings,
        "sealed": time.time(),
    }
    write(LOCK, record)
    (ROOT / "selection.sha256").write_text(digest(LOCK) + "\n")
    publish(calibration=60, calibrating=0, locked=1)
    print("Sealed", digest(LOCK), flush=True)
    return locked()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if not set(args.names) <= set(CANDIDATES):
        parser.error("Unknown development checkpoint")
    if not args.seal or args.names:
        fit(args.names or CANDIDATES)
    if args.seal:
        seal()
