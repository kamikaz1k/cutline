"""Calibrate only the direct gate's scalar sensitivity on development at fixed budgets."""

import argparse
from dataclasses import asdict, replace
import json
import numpy as np

from .corpus import ROOT, write, digest
from .gate import Rule, outputs, frame_scores, threshold
from .score import measure
from .states import Features

BUDGETS = (0.5, 1, 2, 3, 4, 6)


def sweep(split, name="early-head"):
    out = ROOT / name
    lock = out / "locked.json"
    key = json.loads(lock.read_text())
    rule = Rule(**(key["rules"]["head"] if "rules" in key else key["rule"]))
    saved = out / "curve-settings.json"
    settings = dict(model=digest(lock), rules={})
    if split == "test":
        settings = json.loads(saved.read_text())
        if settings["model"] != digest(lock):
            raise ValueError("Model changed")
    rows = Features(split, verify=False)
    pred = np.load(out / f"{split}-verified.npy", allow_pickle=False)
    scores, cls = frame_scores(pred, rows.offsets, rule.late_discount, rule.hits)
    controls = np.repeat([r["kind"] == "ordinary" for r in rows.rows], rows.lengths)
    hours = sum(r["samples"] for r in rows.rows if r["kind"] == "ordinary") / 57600000
    summary = {}
    for limit in BUDGETS:
        if split == "dev":
            cutoff = threshold(
                scores,
                cls,
                rows.offsets,
                controls,
                int(limit * hours),
                rule.hits,
                rule.late_discount,
            )
            config = replace(rule, threshold=cutoff)
            settings["rules"][str(limit)] = asdict(config)
            if limit in (1, 6):
                expected = key["rules"]["strict"] if "rules" in key else key["strict"]
                if config != (Rule(**expected) if limit == 1 else rule):
                    raise ValueError("Different optimization point")
        else:
            config = Rule(**settings["rules"][str(limit)])
        events = outputs(rows, scores, cls, config)
        metrics = measure(rows.rows, events, detail=False)
        reserve = measure(rows.rows, events, reserve=40, detail=False)
        summary[str(limit)] = dict(
            threshold=config.threshold, by500_reserve=reserve["by500"], **metrics
        )
        print(
            split,
            limit,
            metrics["hits"],
            metrics["by500"],
            reserve["by500"],
            metrics["clean_alarms"],
            round(metrics["clean_rate"], 3),
            round(metrics["near_rate"], 3),
        )
    if split == "dev":
        if saved.exists() and json.loads(saved.read_text()) != settings:
            raise ValueError("Refusing to replace sensitivity settings")
        write(saved, settings)
    write(out / f"curve-{split}.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--name", default="early-head")
    args = p.parse_args()
    sweep(args.split, args.name)


if __name__ == "__main__":
    main()
