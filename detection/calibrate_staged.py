"""Calibrate the staged acoustic detector and compare optional spelling recovery."""

import argparse
from dataclasses import asdict, replace
import itertools
import json

import numpy as np

from .corpus import ROOT, digest, write
from .evaluate import decoder, save
from .fit import MODELS
from .gate import Rule, outputs, threshold
from .score import measure
from .staged import StagedRule, frame_scores, load_rule, join
from .states import Features

LOCK = MODELS / "early-staged.json"


def apply(data, y, rule):
    return outputs(data, *frame_scores(y, data.offsets, rule), Rule(rule.threshold, 2, 0))


def calibrate(data, y):
    if any(r["split"] != "dev" for r in data.rows):
        raise ValueError("Only development recordings may calibrate a rule")
    controls = np.repeat([r["kind"] == "ordinary" for r in data.rows], data.lengths)
    hours = sum(r["samples"] for r in data.rows if r["kind"] == "ordinary") / 57600000
    result = []
    for lag, w, boost in itertools.product(
        (2, 3), (0.5, 0.7, 0.9), (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    ):
        initial = StagedRule(0.0, lag, w, boost)
        sc, cls = frame_scores(y, data.offsets, initial)
        limit = threshold(sc, cls, data.offsets, controls, int(hours * 2), 2, 0)
        rule = replace(initial, threshold=limit)
        events = outputs(data, sc, cls, Rule(limit, 2, 0))
        metrics = measure(data.rows, events, reserve=40, detail=False)
        if metrics["clean_rate"] > 2:
            raise ValueError("Exceeded development budget")
        result.append(dict(rule=asdict(rule), metrics=metrics))

    def rank(x):
        v = x["metrics"]
        return v["by500"] + v["by750"], v["by500"], -v["near_alarms"]

    best = max(result, key=rank)
    return best["rule"], result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test"])
    args = p.parse_args()
    split = args.split
    data = Features(split, verify=False)
    pred = np.load(ROOT / "early-head" / (split + "-verified.npy"), allow_pickle=False)
    if split == "dev":
        chosen, review = calibrate(data, pred)
        settings = dict(base=digest(MODELS / "early-head.json"), rule=chosen)
        if LOCK.exists() and json.loads(LOCK.read_text()) != settings:
            raise ValueError("Refusing to overwrite a frozen decision rule")
        print("Selected", settings)
        write(LOCK, settings)
        write(ROOT / "staged-dev-search.json", review)
    rule = load_rule()
    events = apply(data, pred, rule)
    save(data.rows, events, "staged", split)
    save(data.rows, join(events, decoder(split), rule), "stagedtext", split)


if __name__ == "__main__":
    main()
