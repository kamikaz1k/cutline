"""Replay the original and follow-up rules with one shared bounded encoder pass."""

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import ROOT, digest, write
from .field import SETS
from .replay import configure, process, run, PATH
from .staged import Backstop, StagedGate, load_rule


class WithStage:
    def __init__(self, model, rule):
        self.model = model
        self.model.gates["staged"] = StagedGate(rule)
        self.join = Backstop(rule)

    def step(self, x):
        out = self.model.step(x)
        out["stagedtext"] = self.join.step(out["staged"], out["nemo80fast"])
        return out


def setup(directory):
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "staged-inputs.json"
    entry = dict(
        rule=digest(PATH / "early-staged.json"),
        implementation={
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "staged",
                "staged_replay",
                "direct",
                "fast",
                "live",
                "tokens",
                "nemotron",
                "gate",
                "field",
            )
        },
    )
    if marker.exists():
        if json.loads(marker.read_text()) != entry:
            raise ValueError("Stream inputs changed. Choose another name.")
    elif any(directory.glob("live-*.json")):
        raise ValueError("This directory contains an original replay. Choose another name.")
    write(marker, entry)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts", nargs="+", choices=SETS)
    p.add_argument("--variant", default="teacher", choices=["teacher", "int8", "int4"])
    p.add_argument("--name")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if args.name and not args.name.replace("-", "").isalnum():
        p.error("Invalid name")
    make, modes = configure(args.variant)
    rule = load_rule()
    modes = (*modes, "staged", "stagedtext")

    def create():
        return WithStage(make(), rule)

    process(np.zeros(90000, np.float32), create, modes)
    for cohort in args.cohorts:
        folder = ROOT / "replay" / (args.name or args.variant) / cohort
        setup(folder)
        run(cohort, args.variant, create, modes, args)


if __name__ == "__main__":
    main()
