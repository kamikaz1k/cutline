"""Run early and later decisions together with one live encoder pass and one clock."""

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import ROOT, digest, write
from .field import SETS
from .rapid import EarlyGates, MODES, settings
from .replay import configure, process, run, PATH
from .staged_replay import WithStage, setup as stage_setup


class SharedInput:
    """Capture the current quantized causal state for the other two heads."""

    def __init__(self, primary):
        self.primary = primary
        self.frame = None

    def step(self, frame):
        self.frame = frame
        return self.primary.step(frame)


class AllPolicies:
    def __init__(self, primary, params):
        self.shared = SharedInput(primary.classifier)
        primary.classifier = self.shared
        self.main = WithStage(primary, params["stage"])
        self.extra = EarlyGates(params)

    def step(self, block):
        out = self.main.step(block)
        early = self.extra.step(self.shared.frame, out["staged"], out["nemo80fast"])
        return out | early


def setup(folder):
    stage_setup(folder)
    path = folder / "rapid-inputs.json"
    record = dict(
        weights={n: digest(PATH / (n + "-head.json")) for n in ("prefix", "onset")},
        code={n: digest(Path(__file__).with_name(n + ".py")) for n in ("rapid", "rapid_replay")},
    )
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("Short-delay model changed")
    elif any(folder.glob("live-*.json")):
        raise ValueError("Choose a new folder for the short-delay policies")
    write(path, record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts", nargs="+", choices=SETS)
    p.add_argument("--variant", default="teacher", choices=("teacher", "int4", "int8"))
    p.add_argument("--name")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if args.name and not args.name.replace("-", "").isalnum():
        p.error("Invalid replay name")
    make, modes = configure(args.variant)
    params = settings()
    modes = (*modes, "staged", "stagedtext", *MODES)

    def create():
        return AllPolicies(make(), params)

    process(np.zeros(90000, np.float32), create, modes)
    for cohort in args.cohorts:
        folder = ROOT / "replay" / (args.name or args.variant) / cohort
        setup(folder)
        run(cohort, args.variant, create, modes, args)


if __name__ == "__main__":
    main()
