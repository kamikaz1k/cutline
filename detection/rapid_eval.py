"""Fit thresholds on development audio and freeze them before the short-delay comparison."""

import argparse
from dataclasses import asdict, replace
import json

import numpy as np

from .corpus import ROOT, digest, write
from .evaluate import load, export, decoder, save
from .fit import MODELS, setup, onset_rank
from .gate import Rule, apply, frame_scores, outputs, threshold, Merge
from .rapid import QuickRule, offline_scores
from .score import measure, output_path, predictions
from .staged import join, load_rule
from .head import inference
from .states import Features, WINDOWS

LIMITS = (0.5, 1, 2, 3, 4, 6)


def rank_rules(data, pred, rule, budget):
    if any(r["split"] != "dev" for r in data.rows):
        raise ValueError("Use development recordings to set thresholds")
    controls = np.repeat([r["kind"] == "ordinary" for r in data.rows], data.lengths)
    hours = sum(r["samples"] for r in data.rows if r["kind"] == "ordinary") / 57600000
    if isinstance(rule, QuickRule):
        sc, cls = offline_scores(pred, data.offsets, rule)
    else:
        sc, cls = frame_scores(pred, data.offsets, rule.late_discount, rule.hits)
    results = []
    for limit in budget:
        cutoff = threshold(sc, cls, data.offsets, controls, int(limit * hours), 1, 0.0)
        new = replace(rule, threshold=cutoff)
        events = outputs(data, sc, cls, Rule(cutoff, 1, 0.0))
        rec = measure(data.rows, events, reserve=40, detail=False)
        if rec["clean_rate"] > limit:
            raise ValueError("Exceeded calibration budget")
        results.append(dict(limit=limit, rule=asdict(new), metrics=rec))
    return results


def choose(data, y, label, meta, folder):
    fixed = Rule(**meta["best"]["rule"])
    curve = rank_rules(data, y, fixed, LIMITS)
    settings = dict(rules={str(r["limit"]): r["rule"] for r in curve})
    if settings["rules"]["6"] != asdict(fixed):
        raise ValueError("Unexpected change in selected rule")
    if label == "onset":
        candidates = [QuickRule(0, 1, 0, fixed.hits, fixed.late_discount)]
        candidates += [QuickRule(0, a, b) for a in (1, 0.75, 0.5) for b in (0, 0.15, 0.3)]
        table = [rank_rules(data, y, r, (2,))[0] for r in candidates]
        best = max(table, key=lambda rec: onset_rank(rec["metrics"]))
        fast = QuickRule(**best["rule"])
        settings["quick"] = {str(r["limit"]): r["rule"] for r in rank_rules(data, y, fast, LIMITS)}
        write(folder / "quick-search.json", table)
    return settings


def get(split, data, label, device):
    name = label + "-head"
    folder = ROOT / name
    weights = MODELS / (name + ".npz")
    path = weights.with_suffix(".json")
    meta, net = load(name, device)
    if meta["training"]["timing"] != label:
        raise ValueError("Wrong training target")
    common = dict(
        source=meta["digest"],
        type=label,
        recovery=digest(MODELS / "early-staged.json"),
        windows=[list(w) for w in WINDOWS[label]],
    )
    pred = inference(data, net, device)
    if split == "dev":
        original = np.load(folder / "dev-margins.npy", allow_pickle=False)
        np.testing.assert_allclose(pred, original, atol=0.002, rtol=0.0005)
        pred = original
        params = choose(data, pred, label, meta, folder)
        if not weights.exists():
            export(weights, net)
        with np.load(weights, allow_pickle=False) as z:
            for k, value in net.state_dict().items():
                np.testing.assert_array_equal(z[k], value.cpu().numpy())
        config = dict(**common, numpy=digest(weights), **params)
        for file in (path, folder / "locked.json"):
            if file.exists() and json.loads(file.read_text()) != config:
                raise ValueError("Attempt to change frozen onset settings")
            write(file, config)
    else:
        config = json.loads(path.read_text())
        if (
            json.loads((folder / "locked.json").read_text()) != config
            or any(common[k] != config[k] for k in common)
            or config["numpy"] != digest(weights)
        ):
            raise ValueError("Wrong test parameters")
    np.save(folder / (split + "-verified.npy"), pred, allow_pickle=False)
    report = []
    outcomes = {}
    for key in ("rules", "quick"):
        if key not in config:
            continue
        mode = label if key == "rules" else "quick"
        for limit, options in config[key].items():
            if mode == "quick":
                r = QuickRule(**options)
                sc, cls = offline_scores(pred, data.offsets, r)
                events = outputs(data, sc, cls, r.standard())
            else:
                events = apply(data, pred, Rule(**options))
            rec = measure(data.rows, events, reserve=40, detail=False)
            report.append(dict(mode=mode, limit=float(limit), metrics=rec))
            if (mode == "quick" and limit in ("2", "3")) or (
                mode != "quick" and limit in ("1", "6")
            ):
                outcomes[(mode, limit)] = events
    write(folder / f"curve-{split}.json", report)
    return outcomes


def combine(prefix, quick, staged):
    if prefix.keys() != quick.keys() or prefix.keys() != staged.keys():
        raise ValueError("Cannot combine unpaired decisions")
    out = {}
    for k, v in prefix.items():
        m = Merge()
        out[k] = [e for e in sorted(v + quick[k] + staged[k], key=lambda e: e[1]) if m.push(e)]
    return out


def run(split, device):
    data = Features(split)
    pred = get(split, data, "prefix", device) | get(split, data, "onset", device)
    primary = {name: pred[name, "6"] for name in ("prefix", "onset")}
    primary["quick"] = pred["quick", "2"]
    stage = predictions(output_path(split, "staged"), "early")
    primary["rapid"] = combine(pred["prefix", "1"], pred["quick", "3"], stage)
    primary["rapidtext"] = join(primary["rapid"], decoder(split), load_rule())
    for name, alerts in primary.items():
        rec = save(data.rows, alerts, name, split)
        if name == "rapid" and split == "dev" and rec["clean_rate"] > 6:
            raise ValueError("Unexpected false rate")
        print(
            name,
            split,
            "under100",
            rec["under100"],
            "by250",
            rec["by250"],
            "by350",
            rec["by350"],
            "by500",
            rec["by500"],
            "alarms",
            rec["clean_alarms"],
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = p.parse_args()
    setup(args.device)
    run(args.split, args.device)


if __name__ == "__main__":
    main()
