"""Put the locked 938-word alerts on the same three edit clocks as the new audio.

The previous result files remain the source of truth for the original timing
and raw false-alert caps. The simulated masks here discard pure padding.
"""

import argparse
from collections import Counter

from ..bird_data import phones
from ..bird_end import active_trace
from ..cadence.predict import predictions
from ..recovery.evaluate import details
from ..recovery.observations import clocks, inputs, verify
from .fresh_score import GRADES, MODES, grade, stats
from .shared import BUDGETS, C20, ROOT, digest, read, write


def alerts_for(engine, ms, rows):
    if engine == "staged":
        return details("nemotron", ms), None, 80, 240
    if engine == "rapid":
        return (
            read(C20 / f"results/grid10-{ms}-fast-primary.json"),
            predictions("test", "step8"),
            20,
            None,
        )
    if engine == "direct":
        assert ms == 500
        return details("direct-matched", ms), verify("test", rows)["m"], 80, None
    from .evaluate import RESULTS, locked
    from .predict import scores

    assert engine == "student"
    policy = locked()["primary"][str(ms)]
    (entry,) = [
        x
        for x in read(RESULTS / "summary.json")["results"]
        if x["focus"] and x["ms"] == ms
    ]
    assert (
        entry["tag"] == policy["name"]
        and digest(RESULTS / entry["file"]) == entry["sha256"]
    )
    return (
        read(RESULTS / entry["file"]),
        scores("test", entry["tag"]),
        20,
        policy["extension"],
    )


def replay(engine, ms, rows, marks, lens, off, previous):
    prior, logits, hop, extension = alerts_for(engine, ms, rows)
    hits = {r["clip"]: r["signals"] for r in prior["clips"]}
    controls = ("ordinary", "confusable")
    observed = Counter()
    hours = Counter()
    summaries = {mode: [] for mode in MODES}
    for i, row in enumerate(rows):
        times = row["times"]
        kind = row["kind"]
        if kind in controls:
            observed[kind] += len(hits.get(i, []))
            hours[kind] += row["samples"] / 57600000
            continue
        if not times:
            continue
        truth = [
            dict(word=w, label=c, times=ab, first=p, agrees=True)
            for w, c, ab, p in zip(
                row["words"], row["labels"], times, marks[row["id"]], strict=True
            )
        ]
        signals = hits.get(i, [])
        factor = 80 // hop
        seq = slice(factor * off[i], factor * (off[i] + lens[i]))
        trails = {} if logits is None else active_trace(signals, logits[seq], hop=hop)
        events = [
            dict(label=c, time=t, active=[v for _, v, _ in trails.get(t, [])])
            for c, t in signals
        ]
        key = engine if engine == "staged" else str(ms)
        payload = dict(
            shift=0,
            samples=row["samples"],
            events={key: events},
            activeSeconds=0,
            packets=0,
            extensions={key: extension},
        )
        item = dict(
            id=row["id"],
            group=row["speaker"],
            samples=row["samples"],
            raw_count=len(times),
            events=truth,
            agrees=True,
        )
        for mode in MODES:
            summaries[mode].append(grade(item, payload, engine, ms, mode))
    assert all(prior["stats"][k] == observed[k] for k in controls)
    result = {}
    for mode, clips in summaries.items():
        summary = stats(clips)
        assert summary["n"] == 938 and summary["groups"] == 34
        words = [w for c in clips for w in c["words"]]
        for w, old in zip(words, prior["words"], strict=True):
            assert w["id"] == rows[old["clip"]]["id"] and all(
                w[k] == old[k] for k in ("index", "a", "b", "p", "word")
            )
        if engine in ("rapid", "staged"):
            check = previous[f"{engine}-{ms}"][mode]
            assert all(
                summary[k] == check.get(k, 0)
                for k in ("accepted", "full", "open", "pastMS")
            )
        if mode == "common" and engine == "student":
            assert summary["accepted"] == prior["stats"]["accepted"]
        p = GRADES / f"{engine}-old-{ms}-{mode}.json"
        write(p, dict(stats=summary, clips=clips))
        result[mode] = dict(
            file=p.name,
            sha=digest(p),
            stats=summary,
            controlHours=hours,
            raw=observed,
            unmatched=prior["stats"]["unmatched"],
        )
    print(engine, ms, [result[m]["stats"]["accepted"] for m in MODES], dict(observed))
    return result


def main(engines):
    GRADES.mkdir(exist_ok=True)
    rows = inputs("test")
    marks = phones("test", rows)
    lens, off = clocks(rows)
    previous = read(ROOT / "editor.json")
    for engine in engines:
        out = {
            str(ms): replay(engine, ms, rows, marks, lens, off, previous)
            for ms in ((500,) if engine == "direct" else BUDGETS)
        }
        write(GRADES / f"{engine}-old.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--engines",
        nargs="+",
        choices=("staged", "rapid", "direct", "student"),
        default=["staged", "rapid", "direct"],
    )
    main(**vars(p.parse_args()))
