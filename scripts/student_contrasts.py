"""Paired descriptions of what supervision changed. No training or rule selection."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from detection.recovery.evaluate import differences, intervals
from detection.recovery.observations import inputs
from detection.student.shared import LIMITS, ROOT, digest, read, write
from scripts.student_results import ARMS, DELAYS, verified

SUMMARY = ROOT / "results/summary.json"
OUTPUT = ROOT / "results/teacher_comparisons.json"
PAIRS = (
    ("labels", "original"),
    ("labels", "rapid"),
    ("labels", "both"),
    ("labels", "features"),
    ("both", "features"),
)


def contrast(corpus, base, other):
    changes = differences(base, other)
    paired = intervals(corpus, base, other, "speaker")
    assert paired["targets"]["groups"] == 34
    keys = (
        "addedPass",
        "lostPass",
        "netPass",
        "net",
        "ordinary",
        "confusable",
        "unmatched",
    )
    counters = {k: changes[k] for k in keys}
    assert counters["netPass"] == other["stats"]["accepted"] - base["stats"]["accepted"]
    return {"counts": counters, "intervals": paired}


def run(check=False):
    study = verified(ROOT, {str(k): list(v) for k, v in LIMITS.items()})
    if not study:
        raise ValueError("No completed E02 test replay")
    summary = read(SUMMARY)
    corpus = SimpleNamespace(rows=inputs("test"))
    assert len(corpus.rows) == 10610
    records = {}
    for ms in DELAYS:
        cases = {
            v["tag"].split("-")[0]: read(SUMMARY.parent / v["file"])
            for v in summary["results"]
            if v["ms"] == ms and v["tier"] == "primary"
        }
        assert set(cases) == set(ARMS)
        out = records[str(ms)] = {}
        for ref, other in PAIRS:
            change = contrast(corpus, cases[ref], cases[other])
            out[ref + "-to-" + other] = change
            print(
                ms,
                ref,
                other,
                change["counts"]["netPass"],
                [round(x, 1) for x in change["intervals"]["targets"]["passPP"]],
            )
    data = {
        "source": digest(SUMMARY),
        "script": digest(Path(__file__)),
        "contrasts": records,
    }
    if check:
        if data != read(OUTPUT):
            raise ValueError("Paired teacher comparisons changed")
    else:
        write(OUTPUT, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
