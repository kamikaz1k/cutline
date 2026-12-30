"""Freeze development decisions and measure all depths without test-set threshold selection."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..cadence.calibrate import serial_check
from ..cadence.policy import predict
from ..cadence.score import Playback, scenario
from ..recovery.evaluate import differences, intervals
from ..student.evaluate import incumbent
from ..student.shared import BUDGETS, LIMITS
from .calibrate import PROTOCOL, TIERS, best_each, choose, file_for, hash_for, programs
from .common import CAD, ROOT, publish, read, sha, write
from .controls import CONTROL, COSTS, TARGETS
from .package import TAGS, depth
from .predict import folder, names, scores, signature, standalone


def lockfile(bits=4):
    return ROOT / f"w{bits}" / "selection.json"


def result_folder(bits=4):
    return ROOT / f"w{bits}" / "results"


def acceptance(ms, s):
    expected, ordinary, similar = LIMITS[ms]
    assert s["n"] == 938
    allowed = s["ordinary"] <= ordinary and s["confusable"] <= similar
    return {
        "within": allowed,
        "match": allowed and s["accepted"] >= expected,
        "retain": allowed and s["accepted"] >= TARGETS[ms],
    }


def pin(bits):
    files = [
        Path(__file__),
        ROOT / "run.json",
        CAD / "test/index.json",
        Path("detection/recovery/evaluate.py"),
        Path("detection/student/evaluate.py"),
        Path("detection/student/shared.py"),
    ]
    files += [file_for(tag, bits) for tag in TAGS]
    files += [
        standalone(t, bits).with_suffix(".json")
        for tag in TAGS
        for t in names(tag, bits)
    ]
    return {**programs(), **{str(p): sha(p) for p in files}}


def seal(bits=4):
    lock = lockfile(bits)
    if lock.exists():
        return locked(bits)
    assert not (lock.parent / "test").exists()
    run = read(ROOT / "run.json")
    rec = read(ROOT / run["folder"] / "run.json")
    assert rec["spec"]["protocol"] == sha(PROTOCOL)
    assert sha(ROOT / run["folder"] / "run.json") == run["receipt"]
    settings = []
    for tag in TAGS:
        d = read(file_for(tag, bits))
        assert d["signature"] == hash_for(tag, bits)
        assert best_each(d["rows"]) == d["settings"] and len(d["rows"]) == 540
        assert all(r["name"] == tag for r in d["settings"])
        settings += d["settings"]
        for t in names(tag, bits):
            f = standalone(t, bits)
            assert sha(f) == read(f.with_suffix(".json"))["sha256"]
    picked = choose(settings, TAGS)
    data = {
        "tags": list(TAGS),
        "settings": settings,
        "selected": picked,
        "code": pin(bits),
        "sealed": time.time(),
    }
    assert len(settings) == len(TAGS) * len(TIERS) * len(BUDGETS) == 72
    assert len(picked["per_depth"]) == 36
    write(lock, data)
    lock.with_suffix(".sha256").write_text(sha(lock) + "\n")
    if bits == 4:
        publish(sealed=1, test_total=len(TAGS), tested=0)
    print(
        "Sealed", bits, sha(lock), picked["preferred"], picked["one_model"], flush=True
    )
    return data


def locked(bits=4):
    lock = lockfile(bits)
    assert sha(lock) == lock.with_suffix(".sha256").read_text().strip()
    data = read(lock)
    assert data["tags"] == list(TAGS) and data["code"] == pin(bits)
    assert data["selected"] == choose(data["settings"], TAGS)
    return data


def summary_for(name, cfg, d, baseline, waits, nominal, selected, bits):
    ms = cfg["ms"]
    events = predict(d, cfg)
    serial_check(d, cfg, events)
    actual = d.playback(events, ms, cfg["extension"], waits, grid=10, details=True)
    stats = actual["stats"]
    assert stats["n"] == 938 and len(d.rows) == 10610
    measures = {}
    for cost, method in [(nominal, "fixed"), (8.0, "common"), (0.0, "app")]:
        sample = d.playback(events, ms, cfg["extension"], cost, grid=10)["stats"]
        assert all(
            sample[k] == stats[k]
            for k in ("ordinary", "confusable", "matched", "unmatched")
        )
        measures[method] = sample
    target = baseline[ms]
    change = differences(target, actual)
    result = acceptance(ms, stats)
    assert result["within"] == change["within"]
    file = result_folder(bits) / f"{name}-{ms}-{cfg['tier']}.json"
    write(file, actual)
    size = standalone(name, bits).stat().st_size
    return dict(
        tag=name,
        depth=depth(cfg["name"]),
        epoch=int(cfg["name"][-2:]),
        ms=ms,
        tier=cfg["tier"],
        bytes=size,
        half=name.endswith("-half"),
        selected=cfg in selected["per_depth"],
        preferred=cfg["tier"] == "primary"
        and cfg["name"] == selected["preferred"][str(ms)],
        one_model=cfg["tier"] == "primary" and cfg["name"] == selected["one_model"],
        stats=stats,
        change=change,
        interval=intervals(d, target, actual, "speaker"),
        sensitivity=measures,
        file=file.name,
        sha256=sha(file),
        **result,
    )


def grade(bits=4, tags=None):
    doc = locked(bits)
    out = result_folder(bits)
    out.mkdir(exist_ok=True, parents=True)
    baseline = {ms: incumbent(ms) for ms in BUDGETS}
    checks = read(CONTROL)
    assert sha(COSTS) == checks["waits"]
    for ms in BUDGETS:
        assert baseline[ms]["stats"] == checks["results"][str(ms)]["historical"]
    waits = np.load(COSTS, allow_pickle=False)
    rows = []
    total = sum(len(names(t, bits)) for t in TAGS) * len(TIERS) * len(BUDGETS)
    tags = tags or TAGS
    selection = sha(lockfile(bits))
    for tag in TAGS:
        if tag not in tags:
            continue
        for name in names(tag, bits):
            file = out / f"{name}-evaluated.json"
            marker = folder("test", name, bits) / "complete.json"
            assert read(marker)["source"] == signature(name, "test", bits)
            stamp = {"selection": selection, "scores": sha(marker)}
            if not file.exists():
                d = Playback("test", scores("test", name, bits), 20)
                assert d.hours == checks["hours"] and len(d.m) == len(waits)
                nominal = scenario(d.lens // 4)
                scored = []
                for cfg in doc["settings"]:
                    if cfg["name"] != tag:
                        continue
                    row = summary_for(
                        name, cfg, d, baseline, waits, nominal, doc["selected"], bits
                    )
                    scored.append(row)
                    s = row["stats"]
                    print(
                        name,
                        cfg["ms"],
                        cfg["tier"],
                        *[
                            s[k]
                            for k in ("accepted", "ordinary", "confusable", "unmatched")
                        ],
                        "selected" if row["selected"] else "-",
                        row["within"],
                        flush=True,
                    )
                assert len(scored) == 9
                write(file, {"stamp": stamp, "rows": scored})
                del d
            obj = read(file)
            assert obj["stamp"] == stamp
            for row in obj["rows"]:
                assert row["sha256"] == sha(out / row["file"])
            rows.extend(obj["rows"])
            if bits == 4:
                done = sum(len(read(p)["rows"]) for p in out.glob("*-evaluated.json"))
                publish(grading=int(done == total), compared=done, comparisons=total)
    if len(rows) == total:
        assert sum(r["selected"] and not r["half"] for r in rows) == 36
        assert sum(r["preferred"] and not r["half"] for r in rows) == 3
        write(
            out / "summary.json",
            {
                "selection": selection,
                "controls": checks["results"],
                "hours": checks["hours"],
                "rows": rows,
            },
        )
        if bits == 4:
            publish(benchmark=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("seal", "verify", "grade"))
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--bits", type=int, choices=(4, 16), default=4)
    args = parser.parse_args()
    if args.op == "seal":
        seal(args.bits)
    elif args.op == "verify":
        locked(args.bits)
    else:
        assert all(tag in TAGS for tag in args.tags)
        grade(args.bits, args.tags)
