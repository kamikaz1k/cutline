"""Held-out replay only. No threshold search or model fitting."""

from collections import defaultdict

from ..recovery.budget import archived
from ..recovery.evaluate import SUMMARY, details, differences, intervals
from ..recovery.grading import Corpus, pending
from ..recovery.live import distribution
from .artifacts import LOCK, eligible, locked
from .policy import CAPS, REFERENCES, predict
from .predict import predictions
from .shared import BUDGETS, ROOT, digest, publish, read, write

REPORT = ROOT / "results"
SUMMARY_FILE = REPORT / "comparison.json"
METHODS = (
    "adaptive",
    "nemotron",
    "verifier-matched",
    "verifier-adaptive_limit",
    "direct-adaptive_limit",
)


def prior(d):
    source = read(SUMMARY)
    assert len(d.rows) == source["clips"] == 10610
    assert source["hours"] == d.hours
    out = {}
    for ms in BUDGETS:
        group = out[ms] = {}
        for k in METHODS:
            x = details(k, ms)
            assert x["stats"] == source["results"][str(ms)][k]["stats"]
            if k in ("adaptive", "nemotron"):
                assert x == d.baseline(k, ms)
            group[k] = x
        s = group[REFERENCES[ms]]["stats"]
        assert (s["accepted"], s["ordinary"], s["confusable"]) == {
            100: (94, 26, 9),
            250: (589, 31, 15),
            500: (739, 26, 13),
        }[ms]
    return out


def stem(c):
    return ("frozen" if c["name"].startswith("frozen") else "tuned") + "-" + c["tier"]


def paired(d, a, b, bootstrap):
    delta = differences(a, b)
    if bootstrap:
        delta["intervals"] = intervals(d, a, b, "speaker")
    return delta


def main():
    settings = locked()["settings"]
    d = Corpus("test")
    references = prior(d)
    REPORT.mkdir(exist_ok=True)
    processing = archived(d) + 1.0
    waits = pending(processing, d.lens)
    counts = defaultdict(dict)
    recipes = defaultdict(dict)
    scores = defaultdict(dict)
    for name in eligible("test"):
        z = predictions("test", name)
        assert len(d.m) == len(z) and z.shape == (710968, 15, 5)
        d.m = z
        for c in settings:
            if c["name"] != name:
                continue
            ms, k = c["ms"], stem(c)
            alerts = predict(z, d.off, d.owners, c)
            primary = d.playback(alerts, ms, c["extension"], waits, details=True, check=True)
            fast = d.playback(alerts, ms, c["extension"], 8.0)["stats"]
            assert primary["stats"]["n"] == 938
            assert all(
                primary["stats"][s] == fast[s]
                for s in ("n", "matched", "ordinary", "confusable", "unmatched")
            )
            scores[ms][k] = primary
            recipes[ms][k] = c
            write(REPORT / f"{k}-{ms}.json", primary)
            counts[ms][k] = {"stats": primary["stats"], "common": fast, "setting": c}
            print(
                ms,
                k,
                name,
                [
                    primary["stats"][j]
                    for j in ("accepted", "open", "ordinary", "confusable", "unmatched")
                ],
                flush=True,
            )
    for ms in BUDGETS:
        assert len(scores[ms]) == 2 * len(CAPS[ms])
        for k, v in scores[ms].items():
            profile = counts[ms][k]
            ref = REFERENCES[ms]
            others = references[ms].copy()
            if k.startswith("tuned"):
                control = "frozen-" + recipes[ms][k]["tier"]
                others[control] = scores[ms][control]
            profile["versus"] = {
                key: paired(
                    d,
                    item,
                    v,
                    k == "tuned-primary" and key in {ref, "frozen-primary", "nemotron", "adaptive"},
                )
                for key, item in others.items()
            }
            profile["reference"] = ref
            profile["pass"] = profile["versus"][ref]["within"]
    old = {ms: {k: v["stats"] for k, v in g.items()} for ms, g in references.items()}
    source = read(SUMMARY)["results"]
    original = {ms: {k: source[str(ms)][k]["common"] for k in g} for ms, g in references.items()}
    result = {
        "lock": digest(LOCK),
        "cost": distribution(processing),
        "wait": distribution(waits),
        "hours": d.hours,
        "prior": digest(SUMMARY),
        "baselines": old,
        "common": original,
        "results": counts,
    }
    write(SUMMARY_FILE, result)
    publish(graded=1)


if __name__ == "__main__":
    main()
