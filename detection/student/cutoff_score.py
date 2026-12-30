"""Score already locked control cutoffs once against familiar historical results."""

import math
from pathlib import Path

from ..nemotune.evaluate import REPORT
from ..nemotune.precision import PRECISION, check_grids
from ..recovery.decision import apply
from ..recovery.evaluate import details, same_words
from ..recovery.grading import Corpus, adaptive
from ..recovery.live import charge
from ..recovery.predict import scores
from .cutoff import DIR, GROUP, LOCK, TIERS, frozen, original
from .shared import BUDGETS, LIMITS, digest, read, write

RESULTS = DIR / "old.json"
PREVIOUS = REPORT / "prior-grid.json"


def compare(d, ms, configs, previous):
    original_config = original(ms)
    name = original_config["net"]
    y = scores("test", name)
    costs = charge(d, name)
    ext = adaptive(ms)["extension"]
    existing = details("direct-matched", ms)
    canonical = {r["clip"]: r["signals"] for r in existing["clips"] if r["signals"]}
    base = None
    results = {}
    target, ordinary, similar = LIMITS[ms]
    minimum = math.ceil(0.95 * target)
    for key in ("original", *TIERS):
        th = (
            original_config["threshold"]
            if key == "original"
            else configs[key]["threshold"]
        )
        assert th >= original_config["threshold"]
        events = apply(d, y, original_config | {"threshold": th})
        old = d.playback(events, ms, ext, costs, details=True, check=True)
        val = check_grids(d, old, ms, ext, costs)
        s = val["stats"]
        assert s["n"] == 938
        if key == "original":
            assert events == canonical and old["stats"] == existing["stats"]
            assert s == previous[str(ms)]["direct-matched"]
            base = val
        assert base is not None
        paired = list(same_words(base, val))
        extra = sum(w["accepted"] < z["accepted"] for w, z in paired)
        lost = sum(w["accepted"] > z["accepted"] for w, z in paired)
        assert (
            len(paired) == 938
            and s["accepted"] == base["stats"]["accepted"] + extra - lost
        )
        assert all(s[k] <= base["stats"][k] for k in GROUP)
        limits = s["ordinary"] <= ordinary and s["confusable"] <= similar
        file = DIR / f"{ms}-{key}.json"
        retain(file, val)
        results[key] = {
            "name": name,
            "threshold": th,
            "stats": s,
            "gained": extra,
            "lost": lost,
            "within": limits,
            "minimum": minimum,
            "advances": (key == "primary" and limits and s["accepted"] >= minimum),
            "file": file.name,
            "sha": digest(file),
        }
        print(
            ms,
            key,
            s["accepted"],
            s["full"],
            s["open"],
            s["ordinary"],
            s["confusable"],
            s["unmatched"],
            "within",
            limits,
            flush=True,
        )
    return results


def retain(path, value):
    if path.exists():
        assert read(path) == value
    else:
        write(path, value)


def run():
    config = frozen()
    prev = read(PREVIOUS)
    assert prev["inputs"] == digest(PRECISION)
    d = Corpus("test")
    assert len(d.rows) == 10610
    terms = {
        "source": digest(LOCK),
        "program": digest(Path(__file__)),
        "baseline": digest(PREVIOUS),
        "results": {},
    }
    for ms in BUDGETS:
        terms["results"][str(ms)] = compare(
            d, ms, config["settings"][str(ms)], prev["results"]
        )
    retain(RESULTS, terms)
    print(
        "Verified original, primary and strict for all three delays.", digest(RESULTS)
    )


if __name__ == "__main__":
    run()
