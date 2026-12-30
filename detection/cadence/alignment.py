"""Post-selection timing sensitivity on the existing two alignment passes."""

from collections import defaultdict
from copy import copy

import numpy as np

from ..nemotune.evaluate import SUMMARY_FILE
from ..nemotune.predict import predictions as old_predictions
from ..phone_alignment import agrees, anchors
from ..recovery.budget import archived
from ..recovery.evaluate import resample, same_words
from ..recovery.grading import Corpus, adaptive, pending
from .artifacts import LOCK, locked
from .evaluate import RESULT, artifact, references
from .paths import BUDGETS, OUT, digest, read, write
from .predict import predictions
from .score import Playback, scenario


def modify(d, where):
    marks = anchors(d.rows)
    ok = set()
    changed = defaultdict(list)
    for i, words in d.words.items():
        for j, (c, a, b, p) in enumerate(words):
            first, alt = marks[d.rows[i]["id"]][j]
            assert p == (a if first is None else first)
            if agrees([a, b], first, alt):
                ok.add((i, j))
                if where == "context":
                    p = alt[1]
            if first is not None and isinstance(where, int):
                p = min(b - 1, max(a, p + where))
            changed[i].append((c, a, b, p))
    v = copy(d)
    v.words = dict(changed)
    return v, ok


def check(d, record, ms, ext, wait):
    result = {}
    ev = {b["clip"]: b["signals"] for b in record["clips"]}
    for where in (0, -40, 40, "context"):
        v, mask = modify(d, where)
        assert len(mask) == 263
        out = v.playback(ev, ms, ext, wait, details=True, grid=10)
        if where == 0:
            assert out["words"] == record["words"]
            result["agreed"] = sum(
                w["accepted"] for w in out["words"] if (w["clip"], w["index"]) in mask
            )
        if where == "context":
            result[where] = sum(
                w["accepted"] for w in out["words"] if (w["clip"], w["index"]) in mask
            )
        else:
            result[str(where)] = out["stats"]["accepted"]
    assert result["-40"] <= result["0"] <= result["40"]
    return result


def secondary(d, old, new):
    stats = defaultdict(lambda: np.zeros(5))
    for a, b in same_words(old, new):
        key = d.rows[a["clip"]]["speaker"]
        stats[key] += [
            1,
            100 * (b["full"] - a["full"]),
            100 * (b["accepted"] - a["accepted"]),
            a["pastMS"] - b["pastMS"],
            0,
        ]
    for sign, item in ((-1, old), (1, new)):
        for x in item["clips"]:
            if x["clip"] in d.words:
                key = d.rows[x["clip"]]["speaker"]
                stats[key][4] += sign * x["extra"]
    return resample(stats, ["fullPP", "passPP", "savedPerWordMS", "extraPerWordMS"], 145139)


def main():
    locked()
    doc = read(RESULT)
    assert digest(LOCK) == doc["lock"]
    base = Corpus("test")
    f = archived(base) + 1.0
    ref = references(base, f)
    prior = Playback.__new__(Playback)
    prior.__dict__ = base.__dict__.copy()
    prior.hop = 80
    cfg = read(SUMMARY_FILE)["results"]["250"]["tuned-matched"]["setting"]
    old = {}
    intervals = {}
    for ms in BUDGETS:
        if ms == 100:
            ext, wait = adaptive(ms)["extension"], base.waits
        if ms == 250:
            prior.m = old_predictions("test", cfg["name"])
            ext, wait = cfg["extension"], pending(f, base.lens)
        if ms == 500:
            prior.m = base.data["m"]
            ext, wait = 240, base.nemo_times
        a = ref[10, ms]["prior"]
        old[ms] = check(prior, a, ms, ext, wait)
        b = read(artifact(10, ms, "fast-primary"))
        intervals[ms] = secondary(base, a, b)
        ci = doc["results"]["10"][str(ms)]["fast-primary"]["versus"]["prior"]["intervals"][
            "targets"
        ]
        assert np.allclose(ci["passPP"], intervals[ms]["passPP"])
    settings = {ms: doc["results"]["10"][str(ms)]["fast-primary"]["setting"] for ms in BUDGETS}
    (name,) = {c["name"] for c in settings.values()}
    d = Playback("test", predictions("test", name), 20)
    wait = scenario(base.lens, f)
    new = {}
    for ms, c in settings.items():
        new[ms] = check(d, read(artifact(10, ms, "fast-primary")), ms, c["extension"], wait)
        print(ms, old[ms], new[ms], intervals[ms], flush=True)
    write(
        OUT / "alignment.json",
        {"source": digest(RESULT), "prior": old, "new": new, "intervals": intervals},
    )


if __name__ == "__main__":
    main()
