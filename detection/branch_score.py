"""Lock and compare shortened encoder heads. Inputs stop at the sixteenth layer."""

import argparse
import json
from dataclasses import asdict, replace

import numpy as np

from .calibrate_staged import apply
from .corpus import ROOT, digest, write
from .distill import fingerprint
from .evaluate import load, export, save
from .fit import MODELS, setup
from .gate import threshold
from .head import inference
from .score import measure
from .staged import StagedRule, frame_scores
from .states import Features

CANDIDATES = {"bplain": "branch-labels", "bteach": "branch-teacher"}
LOCK = MODELS / "branch-selection.json"


def lock(path, data):
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError(f"Refusing to overwrite {path}")
    write(path, data)


def calibrate(data, y):
    if any(r["split"] != "dev" for r in data.rows):
        raise ValueError("Calibration is restricted to development")
    controls = np.repeat([r["kind"] == "ordinary" for r in data.rows], data.lengths)
    hours = sum(r["samples"] for r in data.rows if r["kind"] == "ordinary") / 57600000
    rule = StagedRule(0.0)
    sc, cls = frame_scores(y, data.offsets, rule)
    limit = threshold(sc, cls, data.offsets, controls, int(2 * hours), 2, 0.0)
    return replace(rule, threshold=limit)


def score(split, device):
    data = Features(split)
    chosen = json.loads(LOCK.read_text()) if split == "test" else {}
    ranks = {}
    configs = {}
    for key, name in CANDIDATES.items():
        meta, net = load(name, device)
        if net.mean.numel() != 1024 or meta["training"]["branch"] != name.split("-")[1]:
            raise ValueError("Wrong encoder depth")
        if key == "bteach" and meta.get("teacher") != fingerprint():
            raise ValueError("Wrong source teacher")
        folder = ROOT / name
        weights = MODELS / (name + ".npz")
        config = weights.with_suffix(".json")
        if split == "test":
            info = json.loads(config.read_text())
            if (
                info["source"] != meta["digest"]
                or info["numpy"] != digest(weights)
                or digest(config) != chosen["settings"][key]
            ):
                raise ValueError("Altered shortened model")
            rule = StagedRule(**info["rule"])
        pred = inference(data, net, device)
        if split == "dev":
            y = np.load(folder / "dev-margins.npy", allow_pickle=False)
            np.testing.assert_allclose(pred, y, atol=0.002, rtol=0.0005)
            pred = y
            rule = calibrate(data, pred)
            if not weights.is_file():
                export(weights, net)
            with np.load(weights, allow_pickle=False) as archive:
                for k, x in net.state_dict().items():
                    np.testing.assert_array_equal(archive[k], x.cpu().numpy())
            lock(
                config,
                dict(variant=key, source=meta["digest"], numpy=digest(weights), rule=asdict(rule)),
            )
        configs[key] = digest(config)
        out = apply(data, pred, rule)
        save(data.rows, out, key, split)
        if split == "dev":
            rec = measure(data.rows, out, reserve=40, detail=False)
            if rec["clean_rate"] > 2:
                raise ValueError("Exceeded limit")
            ranks[key] = [rec["by500"] + rec["by750"], rec["by500"], -rec["near_alarms"]]
    if split == "dev":
        winner = max(ranks, key=ranks.get)
        chosen = dict(selected=winner, name=CANDIDATES[winner], settings=configs, ranks=ranks)
        lock(LOCK, chosen)
        print("Selected", chosen, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = p.parse_args()
    setup(args.device)
    score(args.split, args.device)


if __name__ == "__main__":
    main()
