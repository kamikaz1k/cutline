"""Development-calibrated smoothing comparison after the original held-out results."""

from dataclasses import asdict
import json
import numpy as np

from .corpus import ROOT, write, digest
from .evaluate import decoder, save
from .fit import MODELS
from .gate import WeightedRule, apply, merge, frame_scores, threshold
from .states import Features


def main():
    lock = MODELS / "early-head.json"
    path = MODELS / "early-smooth.json"
    for split in ("dev", "test"):
        data = Features(split, verify=False)
        margins = np.load(ROOT / "early-head" / (split + "-verified.npy"), allow_pickle=False)
        if split == "dev":
            controls = np.repeat([r["kind"] == "ordinary" for r in data.rows], data.lengths)
            hours = sum(r["samples"] for r in data.rows if r["kind"] == "ordinary") / 57600000
            scores, cls = frame_scores(margins, data.offsets, 4, 2, 0.7)
            cutoff = threshold(scores, cls, data.offsets, controls, int(2 * hours), 2, 4)
            rule = WeightedRule(cutoff, 2, 4.0, current=0.7)
            settings = {
                "base": digest(lock),
                "rules": dict(blend=asdict(rule), blendtext=asdict(rule)),
            }
            if path.exists() and json.loads(path.read_text()) != settings:
                raise ValueError("Settings changed")
            write(path, settings)
        else:
            saved = json.loads(path.read_text())
            if saved["base"] != digest(lock):
                raise ValueError("Teacher changed")
            rule = WeightedRule(**saved["rules"]["blend"])
        events = apply(data, margins, rule)
        save(data.rows, events, "blend", split)
        save(data.rows, merge(events, decoder(split)), "blendtext", split)


if __name__ == "__main__":
    main()
