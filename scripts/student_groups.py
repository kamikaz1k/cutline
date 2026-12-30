"""Descriptive 500 ms comparison of the locked detector classes and alert budgets."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from detection.recovery.evaluate import (
    details,
    differences,
    intervals,
    resample,
    same_words,
)
from detection.recovery.observations import inputs
from detection.student.evaluate import RESULTS, incumbent, locked
from detection.student.shared import ROOT, digest, read, write
from matchbox.vocabulary import CLASSES, LABEL

DEST = RESULTS / "class-review.json"
KINDS = ("ordinary", "confusable")


def controls(rows, recorded):
    by_class = defaultdict(Counter)
    for item in recorded["clips"]:
        kind = rows[item["clip"]]["kind"]
        if kind in KINDS:
            for label, _ in item["signals"]:
                by_class[CLASSES[label]][kind] += 1
    for kind in KINDS:
        assert sum(c[kind] for c in by_class.values()) == recorded["stats"][kind]
    return {name: [by_class[name][k] for k in KINDS] for name in CLASSES[1:]}


def breakdown(rows, reference, student):
    grouped = defaultdict(lambda: defaultdict(Counter))
    terms = {}
    for a, b in same_words(reference, student):
        term = a["word"]
        assert a["label"] == LABEL[term]
        meta = rows[a["clip"]]
        assert meta["group_known"] and meta["kind"] == "target"
        grouped[term][meta["speaker"]].update(
            n=1, full=a["accepted"], small=b["accepted"]
        )
    for term in sorted(grouped):
        groups = grouped[term]
        totals = sum(groups.values(), Counter())
        net = totals["small"] - totals["full"]
        top = sorted(groups, key=lambda g: (-groups[g]["n"], g))[:3]
        top_total = sum((groups[g] for g in top), Counter())
        paired = resample(
            {k: [v["n"], 100 * (v["small"] - v["full"])] for k, v in groups.items()},
            ["difference"],
            145139,
        )
        terms[term] = {
            "n": totals["n"],
            "reference": totals["full"],
            "student": totals["small"],
            "net": net,
            "groups": len(groups),
            "largestThree": top_total["n"],
            "netLargestThree": top_total["small"] - top_total["full"],
            "interval": paired["difference"],
        }
    assert set(terms) == set(LABEL)
    for key, expected in (
        ("n", 938),
        ("reference", reference["stats"]["accepted"]),
        ("student", student["stats"]["accepted"]),
    ):
        assert sum(row[key] for row in terms.values()) == expected
    return terms


def main(check=False):
    rows = inputs("test")
    summary = read(RESULTS / "summary.json")
    (choice,) = (r for r in summary["results"] if r["ms"] == 500 and r["focus"])
    assert choice["tag"] == locked()["primary"]["500"]["name"]
    path = RESULTS / choice["file"]
    assert choice["sha256"] == digest(path)
    student = read(path)
    ref = incumbent(500)
    direct_file = ROOT / "cutoff/500-original.json"
    assert (
        digest(direct_file)
        == read(direct_file.parent / "old.json")["results"]["500"]["original"]["sha"]
    )
    prior = read(direct_file)
    assert prior["stats"]["accepted"] == 663
    diff = differences(prior, student)
    uncertainty = intervals(SimpleNamespace(rows=rows), prior, student, "speaker")
    report = {
        "program": digest(Path(__file__)),
        "source": digest(path),
        "words": breakdown(rows, ref, student),
        "alerts": {
            name: controls(rows, record)
            for name, record in (
                ("original", details("nemotron", 500)),
                ("earlybird", prior),
                ("student", student),
            )
        },
        "previous": {
            k: diff[k]
            for k in ("addedPass", "lostPass", "netPass", "ordinary", "confusable")
        },
        "interval": uncertainty["targets"]["passPP"],
    }
    if check:
        assert read(DEST) == report
    else:
        write(DEST, report)
    for term, v in report["words"].items():
        print(
            term,
            v["reference"],
            v["student"],
            v["net"],
            v["groups"],
            v["netLargestThree"],
            [round(x, 1) for x in v["interval"]],
        )
    print(report["previous"], report["interval"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(**vars(parser.parse_args()))
