"""Post hoc, matched-word check of existing stream outputs. No fitting or new inference."""

import runpy
from collections import Counter

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .budget import RESULTS, archived, playback
from .common import BUDGETS, OUT
from .continuous import DEST, audio, report
from .evaluate import PRIMARY, SUMMARY, details
from .grading import Corpus, pending
from .probe_eval import LOCK, locked, scores


def corresponding(rows, ref):
    clips = {c["clip"]: c for c in ref["clips"]}
    selected = {i: clips[r["id"]] for i, r in enumerate(rows) if r["id"] in clips}
    assert len(selected) == len(clips) == len(ref["clips"])
    assert all(rows[i]["kind"] == c["kind"] for i, c in selected.items())
    return selected


def summarize(words, selected):
    # Check every offset. Different alignment rules would invalidate this comparison.
    expected = {(i, j) for i, c in selected.items() for j in range(len(c["events"]))}
    total = Counter()
    for w in words:
        i, j = w["clip"], w["index"]
        if i not in selected:
            continue
        assert (i, j) in expected
        expected.remove((i, j))
        c = selected[i]
        e = c["events"][j]
        assert (e["word"], e["label"]) == (w["word"], w["label"])
        assert (e["a"], e["b"], e.get("first", e["a"])) == tuple(
            c["a"] + w[k] for k in ("a", "b", "p")
        )
        total.update({k: w[k] for k in ("accepted", "open", "full", "pastMS", "matched")})
    assert not expected
    return dict(total)


def main():
    cfg = locked()["selected"]["both"]
    ref, _ = audio("test")
    stream = read(DEST / "test-scores.json")
    alt = read(DEST / "test-alternatives.json")
    meta = read(DEST / "test-layers.json")
    large = read(DEST / "test-layers-scores.json")
    assert ref["pcmSha256"] == stream["source"] == alt["source"] == meta["pcm"]
    assert meta["lock"] == digest(LOCK) and stream["lock"] == alt["selection"] == digest(
        OUT / "lock.json"
    )
    assert large["evidence"] == digest(DEST / "test-layers.json")
    assert meta["sha"] == digest(DEST / "test-layers.npz")
    with np.load(DEST / "test-layers.npz", allow_pickle=False) as data:
        costs = data["times"]
    waits = pending(costs, [len(costs)])
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["ORIGINAL"]
    dummy = np.zeros((len(costs), 8, 5), "f")
    corpus = Corpus("test")
    subset = corresponding(corpus.rows, ref)
    assert len(subset) == 236 and sum(len(c["events"]) for c in subset.values()) == 116
    record = read(RESULTS)
    summary = read(SUMMARY)
    assert record["probes"] == digest(LOCK) and record["test"] == summary["replay"]
    isolated = pending(archived(corpus) + 1.0, corpus.lens)
    y = scores("test", "both")
    output = {
        "source": meta["pcm"],
        "traces": large["evidence"],
        "slow": int((costs > 80).sum()),
        "over80": int((waits > 80).sum()),
        "over250": int((waits > 250).sum()),
        "comparison": {},
        "processing": {},
    }
    for ms in BUDGETS:
        key = str(ms)
        group = output["comparison"][key] = {}
        models = dict(stream["results"][key])
        models.update({name + "-adaptive_limit": s for name, s in alt["results"][key].items()})
        for name in (
            "adaptive",
            PRIMARY,
            "nemotron",
            "direct-adaptive_limit",
            "wait-adaptive_limit",
        ):
            row = details(name, ms)
            assert row["stats"] == summary["results"][key][name]["stats"]
            group[name] = {"isolated": summarize(row["words"], subset), "stream": models[name]}
        a, b = playback(corpus, y, cfg[key], ms, isolated)
        assert all(value == record["results"][key]["both"][k] for k, value in b.items())
        group["both"] = {
            "isolated": summarize(a["words"], subset),
            "stream": large["results"][key]["measured"],
        }
        for v in group.values():
            assert v["stream"]["words"] == 116
            v["stream"] = {k: v["stream"][k] for k in ("accepted", "open", "full", "pastMS")}
        check = output["processing"][key] = {}
        for name, times in (
            ("measured", waits),
            ("serviceOnly", costs),
            ("common", np.full(len(costs), 8.0)),
        ):
            got = report(ref, {"extension": 240}, meta["events"][key], dummy, times, ms, scorer)
            if name != "serviceOnly":
                assert got == large["results"][key][name]
            check[name] = {k: got[k] for k in ("accepted", "open", "full", "pastMS", "controlMS")}
        print(
            ms,
            {k: [v["isolated"]["accepted"], v["stream"]["accepted"]] for k, v in group.items()},
            check["serviceOnly"],
            flush=True,
        )
    write(DEST / "test-audit.json", output)


if __name__ == "__main__":
    main()
