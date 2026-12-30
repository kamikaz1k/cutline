"""Lock development settings before testing direct and joint word detection."""

import argparse
from dataclasses import asdict
import json
import os

import numpy as np
import torch
from .corpus import ROOT, digest, write
from .fit import setup, MODELS
from .gate import Rule, apply, merge, threshold, frame_scores
from .head import Head, inference
from .score import display, measure, predictions, output_path, allowance
from .states import Features


def read(path):
    return json.loads(path.read_text())


def decoder(split):
    out = predictions(output_path(split, "nemo80"), "early")
    return {k: [[c, t - 80] for c, t in events] for k, events in out.items()}


def load(name, device="cpu"):
    info = read(ROOT / name / "selection.json")
    filename = MODELS / info["model"]
    if digest(filename) != info["digest"]:
        raise ValueError("Checkpoint digest mismatch")
    for split in ("train", "dev"):
        if info["inputs"][split] != digest(ROOT / (split + ".jsonl")):
            raise ValueError("Training provenance mismatch")
    saved = torch.load(filename, map_location="cpu", weights_only=True)
    if saved["args"] != info["training"] or saved["selection"] != info["best"]:
        raise ValueError("Selection mismatch")
    args = saved["args"]
    net = Head(args["width"], args["drop"], 1024 if args.get("branch") else 2048)
    net.load_state_dict(saved["state"])
    return info, net.eval().to(device)


def combined_rule(dev, margin, rule, speech):
    if any(r["split"] != "dev" for r in dev.rows):
        raise ValueError("Only development data can set the threshold")
    base = measure(dev.rows, speech, detail=False)
    remaining = int(6 * base["clean_hours"]) - base["clean_alarms"]
    if remaining < 0:
        raise ValueError("No budget left for direct alerts")
    controls = np.repeat([r["kind"] == "ordinary" for r in dev.rows], dev.lengths)
    scores, cls = frame_scores(margin, dev.offsets, rule.late_discount, rule.hits)
    t = threshold(scores, cls, dev.offsets, controls, remaining, rule.hits, rule.late_discount)
    joint = Rule(t, rule.hits, rule.late_discount)
    merged = merge(apply(dev, margin, joint), speech)
    if measure(dev.rows, merged, detail=False)["clean_rate"] > 6:
        raise ValueError("Joint calibration failed")
    return joint


def export(dest, net):
    temp = dest.with_suffix(".temp")
    with temp.open("wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    os.replace(temp, dest)


def save(rows, alerts, model, split):
    out = [dict(id=k, early=v) for k, v in alerts.items()]
    write(ROOT / f"{model}-{split}.json", out)
    summary = measure(rows, alerts)
    write(ROOT / f"score-{model}-{split}.json", summary)
    allowance(rows, alerts, split, model)
    display(summary, split, model)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--name", default="early-head")
    args = p.parse_args()
    if not args.name.replace("-", "").isalnum():
        p.error("Invalid checkpoint name")
    setup(args.device)
    info, net = load(args.name, args.device)
    if info["training"].get("branch"):
        p.error("Use detection.branch_score for single-layer inputs")
    out = ROOT / args.name
    path = MODELS / (args.name + ".json")
    weights = path.with_suffix(".npz")
    if args.split == "test":
        frozen = read(path)
        if frozen["source"] != info["digest"] or frozen["numpy"] != digest(weights):
            raise ValueError("Deployment changed")
        if read(out / "locked.json") != frozen:
            raise ValueError("Settings changed after calibration")
    data = Features(args.split)
    speech = decoder(args.split)
    pred = inference(data, net, args.device)
    if args.split == "dev":
        saved = np.load(out / "dev-margins.npy", allow_pickle=False)
        print("Max margin delta", float(np.max(np.abs(saved - pred))), flush=True)
        np.testing.assert_allclose(pred, saved, atol=0.002, rtol=0.0005)
        rule = Rule(**info["best"]["rule"])
        joint = combined_rule(data, pred, rule, speech)
        if not weights.exists():
            export(weights, net)
        with np.load(weights, allow_pickle=False) as archive:
            for k, v in net.state_dict().items():
                np.testing.assert_array_equal(archive[k], v.cpu().numpy())
        frozen = dict(
            source=info["digest"],
            numpy=digest(weights),
            rules=dict(head=asdict(rule), strict=info["best"]["strict_rule"], combo=asdict(joint)),
        )
        for filename in (path, out / "locked.json"):
            if filename.exists() and read(filename) != frozen:
                raise ValueError("Refusing to change locked settings")
            write(filename, frozen)
    np.save(out / (args.split + "-verified.npy"), pred)
    for name, settings in frozen["rules"].items():
        events = apply(data, pred, Rule(**settings))
        if name == "combo":
            events = merge(events, speech)
        tag = name if args.name == "early-head" else args.name + "-" + name
        save(data.rows, events, tag, args.split)


if __name__ == "__main__":
    main()
