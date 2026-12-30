"""Post-lock diagnostic. Sample four 80 ms clocks from saved 20 ms predictions.

The temporal layers always look back in multiples of 80 ms. The decision rule's
one-tick smoothing and class cooldown must be applied AFTER subsampling.
No threshold fitting, new detector inference or access to training audio.
"""

import runpy
from types import SimpleNamespace

import numpy as np

from .bird_cadence import schedule
from .bird_data import BUDGETS, PILOT, WEIGHTS, read
from .bird_features import Features
from .bird_policy import Development
from .bird_presets import replay
from .bird_replay import BASE
from .earlybird_corpus import digest, write
from .earlybird_metrics import targets

PHASES = (20, 40, 60, 80)
COST = 8


def stride(dense, raw, phase):
    """Always restart the dense clock at the next clip. Never pad with a neighbor."""
    assert phase in PHASES and dense.split == "dev"
    start = phase // 20 - 1
    lens = (dense.lens - start + 3) // 4
    assert (lens > 0).all()
    offsets = np.cumsum(lens) - lens
    result = np.empty((int(lens.sum()), *raw.shape[1:]), dtype=raw.dtype)
    for a, n, b, k in zip(dense.offsets, dense.lens, offsets, lens, strict=True):
        result[b : b + k] = raw[a + start : a + n : 4]
    layout = SimpleNamespace(rows=dense.rows, split="dev", offsets=offsets, lens=lens)
    return layout, result


def stability(records):
    """The four answers are paired for each occurrence, never pooled as extra words."""
    assert len(records) == len(PHASES)
    counts = np.asarray(records, dtype=bool)
    n = counts.shape[1]
    successes = counts.sum(axis=0)
    return {
        "targets": n,
        "by_phase": counts.sum(axis=1).tolist(),
        "all": int(sum(successes == 4)),
        "none": int(sum(successes == 0)),
        "changing": int(sum((successes > 0) & (successes < 4))),
        "histogram": np.bincount(successes, minlength=5).tolist(),
    }


def measure_dev(raw, layout, cfg):
    from .bird_data import phones

    marks = phones("dev", layout.rows)
    links = {key: [(v, None) for v in seq] for key, seq in marks.items()}
    result = {}
    passes = {ms: [] for ms in BUDGETS}
    for phase in PHASES:
        sampled, logits = stride(layout, raw, phase)
        dev = Development(sampled, phase=phase)
        events = dev.events(logits, cfg["rule"])
        score = dev.grade(events, cost=COST)
        specific = dev.grade(dev.events(logits, cfg["profiles"]["delay100_f20"]["rule"]), cost=COST)
        score["specific100"] = specific["100"]
        score["specificControls"] = [specific["ordinary"], specific["confusable"]]
        signals = {r["id"]: events.get(i, []) for i, r in enumerate(layout.rows)}
        for ms in BUDGETS:
            detail = targets(layout.rows, links, signals, None, ms, fixed=COST)
            accepted = [w["accepted"] for w in detail]
            assert sum(accepted) == score[str(ms)]
            passes[ms].append(accepted)
        result[phase] = score
        del logits
    return {"phases": result, "stability": {ms: stability(passes[ms]) for ms in BUDGETS}}


def measure_stream(cfg):
    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["score"]
    ref = read(BASE / "test-reference.json")
    baseline = read(PILOT / "serial" / "continuous.json")
    fast = PILOT / "serial-20"
    assert digest(WEIGHTS / "detector.json") == read(fast / "detector.json")["primary"]
    assert read(fast / "continuous.json")["pcm"] == ref["pcmSha256"] == baseline["pcm"]
    with np.load(fast / "continuous.npz", allow_pickle=False) as source:
        raw = source["signals"]
    passes = {ms: [] for ms in BUDGETS}
    results = {}

    def alerts(scores, phase, rule):
        decisions = replay(scores, np.zeros((len(scores), 2)), rule)["signals"]
        return [
            {"label": c, "heard": tick + phase - 20, "ready": tick + phase - 20 + COST}
            for c, tick in decisions
        ]

    for phase in PHASES:
        scores = raw[phase // 20 - 1 :: 4]
        events = alerts(scores, phase, cfg)
        if phase == 20:
            assert events == [{**v, "ready": v["heard"] + COST} for v in baseline["alerts"]]
        record = {}
        for ms in BUDGETS:
            result, detail = scorer(ref, events, ms)
            passes[ms].append([w["accepted"] for w in detail])
            record[str(ms)] = result["matching"]["accepted"]
            record[f"strict{ms}"] = result["matching"]["full"]
            if ms == 250:
                record["matched"] = result["matching"]["matched"]
                record["controlMS"] = result["player"]["controlMS"]
        separate = alerts(scores, phase, cfg["profiles"]["delay100_f20"])
        record["specific100"] = scorer(ref, separate, 100)[0]["matching"]["accepted"]
        results[phase] = record
    return {"phases": results, "stability": {ms: stability(passes[ms]) for ms in BUDGETS}}


def diagnostic():
    config = WEIGHTS / "detector.json"
    cfg = read(config)
    folder = PILOT / f"run-{cfg['run']:02d}" / "hop-20"
    receipt = read(folder / "receipt.json")
    path = folder / "dev.npy"
    assert receipt["scores"] == digest(path)
    candidate = WEIGHTS / f"candidate-{cfg['run']:02d}.json"
    assert digest(candidate) == receipt["config"]
    for k in ("encoder_sha256", "sha256", "rule"):
        assert cfg[k] == read(candidate)[k]
    dense = schedule(Features("dev", verify=False), 20)
    signal = np.load(path, mmap_mode="r", allow_pickle=False)
    assert signal.shape == (dense.ticks, 8, 5)
    results = {"config": digest(config), "cost": COST, "continuous": measure_stream(cfg)}
    results["development"] = measure_dev(signal, dense, cfg)
    for key in ("development", "continuous"):
        print(key, results[key]["stability"])
        for phase, v in results[key]["phases"].items():
            print(phase, [v[str(ms)] for ms in BUDGETS], v["specific100"], v.get("ordinary"))
    write(PILOT / "phase-diagnostic.json", results)


if __name__ == "__main__":
    diagnostic()
