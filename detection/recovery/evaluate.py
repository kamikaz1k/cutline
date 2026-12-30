"""Paired, locked test comparison. No threshold fitting takes place here."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .calibrate import LOCK, locked
from .common import BUDGETS, OUT, publish
from .decision import apply
from .grading import Corpus, adaptive
from .live import charge
from .predict import scores

RESULTS = OUT / "results"
SUMMARY = RESULTS / "comparison.json"
PRIMARY = "verifier-matched"
TIERS = (PRIMARY, "verifier-adaptive_limit", "verifier-preserve", "verifier-guarded")


def same_words(a, b):
    for old, new in zip(a["words"], b["words"], strict=True):
        assert all(old[k] == new[k] for k in ("clip", "index", "label", "word", "a", "b", "p"))
        yield old, new


def differences(a, b):
    changes = Counter(
        dict.fromkeys(
            [
                "rescued",
                "newOpen",
                "rescuedPass",
                "rescuedAnyPass",
                "halfMuted",
                "touchedCorrect",
                "addedMatch",
                "lostMatch",
                "addedPass",
                "lostPass",
                "rescuedWhole",
                "rescuedIncidental",
                "rescuedTailMS",
            ],
            0,
        )
    )
    word = defaultdict(Counter)
    for old, new in same_words(a, b):
        rescued = bool(old["open"] and not new["open"])
        new_open = bool(not old["open"] and new["open"])
        changes["rescued"] += rescued
        changes["newOpen"] += new_open
        changes["rescuedPass"] += int(rescued and new["accepted"])
        changes["rescuedAnyPass"] += int(rescued and new["usable"])
        changes["rescuedWhole"] += int(rescued and new["full"])
        changes["touchedCorrect"] += int(rescued and new["matchedOverlap"])
        changes["rescuedIncidental"] += int(rescued and not new["matchedOverlap"])
        changes["halfMuted"] += int(rescued and 2 * new["audibleMS"] <= new["b"] - new["a"])
        if rescued:
            changes["rescuedTailMS"] += old["pastMS"] - new["pastMS"]
        changes["addedMatch"] += int(not old["matched"] and new["matched"])
        changes["lostMatch"] += int(old["matched"] and not new["matched"])
        changes["addedPass"] += int(not old["accepted"] and new["accepted"])
        changes["lostPass"] += int(old["accepted"] and not new["accepted"])
        word[old["word"]].update(
            n=1,
            rescued=int(rescued),
            lost=int(new_open),
            passed=new["accepted"],
            original=old["accepted"],
            left=new["open"],
            before=old["open"],
            savedMS=old["pastMS"] - new["pastMS"],
        )
    aa, bb = a["stats"], b["stats"]
    changes["net"] = aa["open"] - bb["open"]
    changes["netMatch"] = bb["matched"] - aa["matched"]
    changes["netPass"] = bb["accepted"] - aa["accepted"]
    changes["savedMS"] = aa["pastMS"] - bb["pastMS"]
    for k in (
        "ordinary",
        "confusable",
        "unmatched",
        "ordinaryMS",
        "confusableMS",
        "extraMS",
        "ordinaryCuts",
        "confusableCuts",
    ):
        changes[k] = bb[k] - aa[k]
    assert changes["net"] == changes["rescued"] - changes["newOpen"]
    assert changes["netMatch"] == changes["addedMatch"] - changes["lostMatch"]
    assert changes["netPass"] == changes["addedPass"] - changes["lostPass"]
    return {
        **dict(changes),
        "within": all(changes[k] <= 0 for k in ("ordinary", "confusable")),
        "words": dict(word),
    }


def resample(groups, keys, seed, draws=5000):
    arr = np.array([v for _, v in sorted(groups.items())], dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    out = []
    for left in range(0, draws, 250):
        batch = rng.integers(0, n, size=(min(250, draws - left), n))
        v = arr[batch].sum(axis=1)
        out.append(v[:, 1:] / v[:, :1])
    q = np.percentile(np.concatenate(out), [2.5, 97.5], axis=0).T.tolist()
    return {"groups": n, **dict(zip(keys, q, strict=True))}


def intervals(d, a, b, unit):
    assert unit in ("recording", "speaker")
    rows = d.rows
    if unit == "speaker":
        assert all(r["group_known"] for r in rows)
    group = defaultdict(lambda: np.zeros(5))
    for old, new in same_words(a, b):
        group[rows[old["clip"]][unit]] += [
            1,
            100 * (old["open"] - new["open"]),
            100 * (new["accepted"] - old["accepted"]),
            old["pastMS"] - new["pastMS"],
            100 * (new["matched"] - old["matched"]),
        ]
    metrics = {"targets": resample(group, ["netPP", "passPP", "savedMS", "matchPP"], 145139)}
    old = {c["clip"]: c for c in a["clips"]}
    new = {c["clip"]: c for c in b["clips"]}
    for kind in ("ordinary", "confusable"):
        errors = defaultdict(lambda: np.zeros(3))
        for i, r in enumerate(rows):
            if r["kind"] != kind:
                continue
            diff = [
                new.get(i, {}).get(k, 0) - old.get(i, {}).get(k, 0) for k in ("alerts", "removed")
            ]
            errors[r[unit]] += [r["samples"] / 57600000, diff[0], diff[1] / 1000]
        metrics[kind] = resample(errors, ["extraPH", "extraSecH"], 82198)
    return metrics


def details(name, ms):
    return read(RESULTS / f"{name}-{ms}.json")


def compare(d, config, ref, second, waits):
    ms = config["ms"]
    name = config["kind"] + "-" + config["tier"]
    hits = apply(d, second, config)
    ext = adaptive(ms)["extension"]
    scored = d.playback(hits, ms, ext, waits, details=True, check=True)
    common = d.playback(hits, ms, ext, 8.0)["stats"]
    row = {"setting": config, "stats": scored["stats"], "common": common}
    for k in ("adaptive", "nemotron"):
        row[k] = differences(ref[k], scored)
        if name in TIERS:
            row[k]["intervals"] = {
                unit: intervals(d, ref[k], scored, unit) for unit in ("recording", "speaker")
            }
    write(RESULTS / f"{name}-{ms}.json", scored)
    return name, row


def main():
    lock = locked()
    d = Corpus("test")
    RESULTS.mkdir(exist_ok=True)
    refs = {}
    results = {str(ms): {} for ms in BUDGETS}
    for ms in BUDGETS:
        refs[ms] = {}
        for k in ("adaptive", "nemotron"):
            primary = refs[ms][k] = d.baseline(k, ms)
            write(RESULTS / f"{k}-{ms}.json", primary)
            results[str(ms)][k] = {
                "stats": primary["stats"],
                "common": d.baseline(k, ms, True)["stats"],
            }
        print(ms, "Baselines checked", flush=True)

    @lru_cache(maxsize=1)
    def load(name):
        return (scores("test", name) if name else None), charge(d, name)

    for j, config in enumerate(sorted(lock["settings"], key=lambda s: s["net"] or ""), 1):
        ms = config["ms"]
        name, entry = compare(d, config, refs[ms], *load(config["net"]))
        stats = entry["stats"]
        assert name not in results[str(ms)]
        results[str(ms)][name] = entry
        if name in TIERS:
            print(
                ms,
                name,
                "matched/pass/untouched/ordinary/similar",
                [stats[k] for k in ("matched", "accepted", "open", "ordinary", "confusable")],
                "rescued/newly open",
                entry["adaptive"]["rescued"],
                entry["adaptive"]["newOpen"],
                flush=True,
            )
        publish(evaluated=j, settings=len(lock["settings"]))
    info = {
        "lock": digest(LOCK),
        "replay": digest(OUT / "test/receipt.json"),
        "hours": d.hours,
        "timing": digest(OUT / "timing.json"),
        "clips": len(d.rows),
        "results": results,
    }
    write(SUMMARY, info)
    print("Verified", digest(SUMMARY), flush=True)


if __name__ == "__main__":
    main()
