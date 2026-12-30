"""Send only aggregate counts and sizes to the existing private progress dashboard."""

import time

from ..student.shared import BUDGETS
from .calibrate import TIERS, file_for
from .common import ROOT, publish, read, sha
from .controls import CONTROL
from .evaluate import acceptance, locked, result_folder
from .package import TAGS, depth, path

METRICS = {
    "h": "accepted",
    "o": "ordinary",
    "c": "confusable",
    "w": "full",
    "u": "open",
    "x": "unmatched",
}
CODES = dict(zip(TIERS, "psg", strict=True))


def stamp(out, key, s, test=True):
    assert s["n"] == (938 if test else 764)
    for suffix, k in METRICS.items():
        if test or suffix in "hoc":
            out[key + suffix] = s[k]


def development(out):
    for name in TAGS:
        file = file_for(name)
        if file.is_file():
            obj = read(file)
            data = [c for c in obj["settings"] if c["tier"] == "primary"]
            assert len(data) == 3 and {c["ms"] for c in data} == set(BUDGETS)
            prefix = f"v{depth(name)}e{int(name[-2:])}_"
            out[prefix + "b"] = path(name).stat().st_size
            for cfg in data:
                stamp(out, prefix + str(cfg["ms"]), cfg["dev"], False)
    return out


def controls(out):
    refs = read(CONTROL)["results"]
    for ms in BUDGETS:
        key = f"r{ms}"
        s = refs[str(ms)]
        out[key + "m"] = s["target"]
        out[key + "a"] = s["app"]["accepted"]
        stamp(out, key, s["historical"])
    return out


def results(out):
    doc = locked()
    for cfg in doc["selected"]["per_depth"]:
        if cfg["tier"] == "primary":
            out[f"pick{depth(cfg['name'])}_{cfg['ms']}"] = int(cfg["name"][-2:])
    fresh = ROOT / "validation" / "summary.json"
    extra = read(fresh) if fresh.is_file() else {}
    teacher = ROOT / "w4/stream/teacher-mix.json"
    if teacher.is_file():
        saved = read(teacher)
        assert all(saved["matchesPrior"].values())
        out["full_tuned_speed"] = saved["stats"]["throughput"]
    extras = {"l": "long", "n": "ordinary", "y": "confusable"}
    fresh_rows = {
        (r["tag"], r["tier"], r["ms"], r["set"]): r["app"]["stats"]["extra"]
        for r in extra.get("rows", [])
        if r["set"] in extras.values()
    }
    for ms in BUDGETS:
        if extra:
            for k, sample in extras.items():
                out[f"r{ms}{k}"] = extra["controls"][f"{sample}-{ms}-app"]["stats"][
                    "extra"
                ]
    for name in TAGS:
        for su in ("", "-half") if depth(name) == 6 else ("",):
            file = result_folder() / (name + su + "-evaluated.json")
            if not file.exists():
                continue
            record = read(file)
            assert record["stamp"]["selection"] == sha(ROOT / "w4/selection.json")
            speed = ROOT / "w4/stream" / (name + su + "-mix.json")
            for r in record["rows"]:
                if not r["selected"]:
                    continue
                ms = r["ms"]
                key = f"{CODES[r['tier']]}{ms}_{r['depth']}{'f' if su else ''}_"
                assert r["tag"] == name + su and key + "h" not in out
                assert r["stats"]["n"] == 938
                assert all(r[k] == v for k, v in acceptance(ms, r["stats"]).items())
                assert r["sha256"] == sha(result_folder() / r["file"])
                stamp(out, key, r["stats"])
                out[key + "e"] = r["epoch"]
                out[key + "b"] = r["bytes"]
                out[key + "a"] = r["sensitivity"]["app"]["accepted"]
                out[key + "g"] = r["change"]["addedPass"]
                out[key + "d"] = r["change"]["lostPass"]
                out[key + "j"] = int(r["preferred"] and not su)
                if speed.is_file():
                    out[key + "s"] = read(speed)["stats"]["throughput"]
                for code, sample in extras.items():
                    row_key = (r["tag"], r["tier"], ms, sample)
                    if row_key in fresh_rows:
                        out[key + code] = fresh_rows[row_key]
    out["package_layer"] = depth(doc["selected"]["one_model"])
    out["package_epoch"] = int(doc["selected"]["one_model"][-2:])
    return out


def precision(out):
    """Export independent FP16 picks beside the 4-bit test, never as replacements."""
    base = result_folder(16)
    if not (base / "summary.json").is_file():
        return
    data = read(base / "summary.json")
    assert data["selection"] == sha(ROOT / "w16/selection.json")
    chosen = locked(16)["selected"]["per_depth"]
    for cfg in chosen:
        name, ms, tier = cfg["name"], cfg["ms"], cfg["tier"]
        (record,) = [
            r
            for r in data["rows"]
            if r["selected"]
            and r["tag"] == name
            and r["ms"] == ms
            and r["tier"] == tier
        ]
        assert record["sha256"] == sha(base / record["file"])
        assert all(record[k] == v for k, v in acceptance(ms, record["stats"]).items())
        key = f"fp{CODES[tier]}{ms}_{depth(name)}_"
        stamp(out, key, record["stats"])
        out[key + "e"] = record["epoch"]
        out[key + "b"] = record["bytes"]
    out["fp_ready"] = len(chosen)


def streaming(out):
    from .profile import DEST, previous, targets
    from .times import verified

    if not (DEST / "teacher.json").exists():
        return
    names = targets()
    if not all((DEST / (tag + ".json")).exists() for tag in names):
        return
    for tag, row in verified().items():
        t = row["timing"]
        key = "time_" + tag.replace("-", "_")
        out[key] = t["speed"]
        out[key + "_p95"] = t["step"]["p95"]
        out[key + "_long"] = t["over"]
    old = previous()
    assert [r[0] for r in old] == [
        "Original",
        "Tuned 20 ms",
        "Earlybird",
        "Earlybird E02",
    ]
    for k, r in zip(("original", "tuned", "bird", "e02"), old, strict=True):
        out["earlier_" + k] = r[-1]
    out["time_ready"] = len(names)


def sync():
    out = development(controls({}))
    if (ROOT / "w4/selection.sha256").exists():
        results(out)
        precision(out)
        streaming(out)
    ready = sum(k.startswith("v") and k.endswith("b") for k in out)
    total = sum(k.startswith("p") and k.endswith("_b") for k in out)
    publish(
        cards_ready=ready,
        cards_test=total,
        cards_version=time.time_ns() // 1_000_000,
        **out,
    )
    print(
        "Dashboard",
        ready,
        "development checkpoints,",
        total,
        "primary rows",
        flush=True,
    )
    return out


if __name__ == "__main__":
    sync()
