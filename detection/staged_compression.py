"""Apply the frozen two-stage rule to the previously measured compressed encoders."""

import json
import numpy as np

from .calibrate_staged import apply, LOCK
from .corpus import ROOT, write, digest
from .staged import load_rule, join
from .score import measure
from .states import Features


def evaluate(bits, split):
    src = ROOT / f"compressed-{bits}-{split}"
    rule = load_rule()
    rows = Features(split, verify=False)
    manifest = json.loads((src / "inputs.json").read_text())
    if (
        manifest["order"] != digest(rows.src / "summary.json")
        or manifest["detector"] != json.loads(LOCK.read_text())["base"]
    ):
        raise ValueError("Different detector or record order")
    margins = []
    spellings = {}
    for j, (_, lengths, off) in enumerate(rows.shards):
        path = src / f"batch-{j:04}.npz"
        rec = json.loads(path.with_suffix(".json").read_text())
        if rec["sha"] != digest(path):
            raise ValueError("Changed batch")
        with np.load(path, allow_pickle=False) as f:
            m = f["margin"]
            if len(m) != int(lengths.sum()):
                raise ValueError("Mismatched duration")
            margins.append(m)
        for r, ev in zip(rows.rows[off : off + len(lengths)], rec["alerts"], strict=True):
            spellings[r["id"]] = ev
    acoustic = apply(rows, np.concatenate(margins), rule)
    result = dict(inputs=digest(src / "inputs.json"), rule=digest(LOCK), policies={})
    for name, events in (("staged", acoustic), ("stagedtext", join(acoustic, spellings, rule))):
        stats = measure(rows.rows, events)
        reserve = measure(rows.rows, events, reserve=40, detail=False)
        result["policies"][name] = dict(
            **stats, by500_reserve=reserve["by500"], by750_reserve=reserve["by750"]
        )
        print(
            bits,
            split,
            name,
            stats["hits"],
            stats["by500"],
            reserve["by500"],
            stats["by750"],
            reserve["by750"],
            stats["clean_alarms"],
            stats["positive_alarms"],
        )
        write(src / (name + ".json"), events)
    write(src / "staged-summary.json", result)


def main():
    selected = json.loads((ROOT / "compression-choice.json").read_text())["selected"]
    for n in (4, 8):
        evaluate(n, "dev")
    if selected != 16:
        evaluate(selected, "test")


if __name__ == "__main__":
    main()
