"""Expose the dev-calibrated 2/h threshold and an exploratory ASR backstop."""

import json
import numpy as np

from .corpus import ROOT, write, digest
from .evaluate import decoder, save
from .fit import MODELS
from .gate import Rule, apply, merge
from .states import Features


def main():
    src = ROOT / "early-head"
    fixed = json.loads((src / "curve-settings.json").read_text())
    locked = MODELS / "early-head.json"
    if fixed["model"] != digest(locked):
        raise ValueError("Different teacher")
    preset = fixed["rules"]["2"]
    config = {"base": fixed["model"], "rules": {"balanced": preset, "assisted": preset}}
    path = MODELS / "early-presets.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Settings are frozen")
    write(path, config)
    for split in ("dev", "test"):
        sample = Features(split, verify=False)
        margins = np.load(src / (split + "-verified.npy"), allow_pickle=False)
        direct = apply(sample, margins, Rule(**preset))
        joined = merge(direct, decoder(split))
        save(sample.rows, direct, "balanced", split)
        save(sample.rows, joined, "assisted", split)


if __name__ == "__main__":
    main()
