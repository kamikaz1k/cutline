"""Replay exactly the selected settings. Do not refit on this set."""

from ..nemotune.audit import alerts
from ..nemotune.evaluate import REPORT as OLD
from ..nemotune.evaluate import SUMMARY_FILE
from ..nemotune.policy import REFERENCES
from ..nemotune.precision import PRECISION, check_grids
from ..nemotune.predict import predictions as previous
from ..recovery.budget import archived
from ..recovery.evaluate import details, differences, intervals
from ..recovery.grading import Corpus, adaptive, pending
from ..recovery.live import distribution
from .artifacts import LOCK, available, locked
from .paths import BUDGETS, OUT, digest, publish, read, write
from .policy import CAPS, HOPS, predict
from .predict import folder, predictions
from .score import Playback, scenario

RESULT = OUT / "comparison.json"
GRIDS = (20, 10)
EXPECTED = {
    20: {100: (94, 26, 9), 250: (589, 31, 15), 500: (739, 26, 13)},
    10: {100: (102, 26, 9), 250: (597, 22, 8), 500: (741, 26, 13)},
}


def references(d, full):
    """Read the old word decisions and reproduce the 10 ms edit grid exactly."""
    a, b = read(SUMMARY_FILE), read(PRECISION)
    assert a["hours"] == d.hours and b["source"] == digest(SUMMARY_FILE)
    assert a["cost"] == distribution(full)
    w = pending(full, d.lens)
    baselines = {}
    for ms in BUDGETS:
        k = str(ms)
        ref = REFERENCES[ms]
        old = a["results"][k]["tuned-matched"]
        prev = details(ref, ms)
        assert prev["stats"] == a["baselines"][k][ref]
        candidate = read(OLD / f"tuned-matched-{ms}.json")
        assert old["stats"] == candidate["stats"]
        c = old["setting"]
        d.m = previous("test", c["name"])
        finer = check_grids(d, candidate, ms, c["extension"], w)
        assert finer["stats"] == b["results"][k]["matched"]["stats"]
        d.m = d.data["m"]
        if ms == 250:
            best10 = finer
        else:
            ext, lat = (adaptive(ms)["extension"], d.waits) if ms == 100 else (240, d.nemo_times)
            best10 = check_grids(d, prev, ms, ext, lat)
            assert best10["stats"] == b["results"][k]["prior"]
        for grid, prior, tuned in ((20, prev, candidate), (10, best10, finer)):
            grp = baselines[grid, ms] = {"prior": prior, "old": tuned}
            s = grp["prior"]["stats"]
            assert (s["accepted"], s["ordinary"], s["confusable"]) == EXPECTED[grid][ms]
        baselines[8, ms] = {"prior": a["common"][k][ref], "old": old["common"]}
    return baselines


def delta(d, a, b, bootstrap):
    diff = differences(a, b)
    diff["withinAll"] = diff["within"] and diff["unmatched"] <= 0
    diff["win"] = diff["within"] and diff["netPass"] > 0
    diff["churn"] = alerts(d.rows, a, b)
    if bootstrap:
        diff["intervals"] = intervals(d, a, b, "speaker")
    return diff


def artifact(grid, ms, label):
    return OUT / f"grid{grid}-{ms}-{label}.json"


def collect(d, alerts, c, w, grid):
    out = d.playback(alerts, c["ms"], c["extension"], w, details=True, check=grid == 20, grid=grid)
    assert out["stats"]["n"] == 938
    return out


def compare_clocks(d, c, w, slower, alerts):
    ext = c["extension"]
    a, b = (collect(d, alerts, c, w, g) for g in GRIDS)
    assert all(v["accepted"] >= u["accepted"] for u, v in zip(a["words"], b["words"], strict=True))
    test = {
        "common": d.playback(alerts, c["ms"], ext, 8.0)["stats"],
        "slower": d.playback(alerts, c["ms"], ext, slower)["stats"],
    }
    for item in [b["stats"], *test.values()]:
        assert all(
            a["stats"][q] == item[q] for q in ("matched", "ordinary", "confusable", "unmatched")
        )
    return a, b, test


def main():
    settings = locked()["settings"]
    OUT.mkdir(exist_ok=True)
    d = Corpus("test")
    full = archived(d) + 1.0
    baselines = references(d, full)
    w = scenario(d.lens, full, 8.0)
    slower = scenario(d.lens, full * 1.5, 14.0)
    assert len(w) == 2843872
    results = {g: {ms: {} for ms in BUDGETS} for g in GRIDS}
    markers = {}
    for name in available("test"):
        z = predictions("test", name)
        markers[name] = digest(folder("test", name) / "complete.json")
        clocks = {h: Playback("test", z, h) for h in HOPS}
        assert all(q.rows == d.rows and q.words == d.words for q in clocks.values())
        for cfg in settings:
            if cfg["name"] != name:
                continue
            ms, hop, tier = cfg["ms"], cfg["hop"], cfg["tier"]
            conditions = [("slow", False)] if hop == 80 else [("fast", False), ("thin", True)]
            for tag, thin in conditions:
                hits = predict(clocks[hop], cfg, thin)
                active = 80 if thin else hop
                stride = active // 20
                a, b, extra = compare_clocks(
                    clocks[active], cfg, w[::stride], slower[::stride], hits
                )
                label = f"{tag}-{tier}"
                for grid, rec in zip(GRIDS, (a, b), strict=True):
                    write(artifact(grid, ms, label), rec)
                    s = rec["stats"]
                    results[grid][ms][label] = {
                        "stats": s,
                        "setting": cfg,
                        **(extra if grid == 20 else {}),
                    }
                    if tag == "fast":
                        print(
                            "grid",
                            grid,
                            ms,
                            label,
                            name,
                            [
                                s[k]
                                for k in ("accepted", "open", "ordinary", "confusable", "unmatched")
                            ],
                            flush=True,
                        )
        del z, clocks
    for grid in GRIDS:
        for ms in BUDGETS:
            group = results[grid][ms]
            for tag, rec in baselines[grid, ms].items():
                group[tag] = {"stats": rec["stats"]}
                if grid == 20:
                    group[tag]["common"] = baselines[8, ms][tag]
            for tier in CAPS[ms]:
                cur = f"fast-{tier}"
                q = read(artifact(grid, ms, cur))
                assert q["stats"] == group[cur]["stats"]
                before = dict(baselines[grid, ms])
                for label in ("slow", "thin"):
                    before[label] = read(artifact(grid, ms, f"{label}-{tier}"))
                group[cur]["versus"] = {
                    label: delta(d, a, q, label == "prior" or (tier == "primary" and grid == 20))
                    for label, a in before.items()
                }
            print("done", grid, ms, flush=True)
    write(
        RESULT,
        {
            "lock": digest(LOCK),
            "scores": markers,
            "prior": digest(SUMMARY_FILE),
            "precision": digest(PRECISION),
            "hours": d.hours,
            "clips": len(d.rows),
            "full": distribution(full),
            "wait": distribution(w),
            "slowerWait": distribution(slower),
            "results": results,
        },
    )
    publish(graded=1)


if __name__ == "__main__":
    main()
