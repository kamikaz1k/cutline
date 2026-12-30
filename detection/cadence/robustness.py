"""Post-hoc stress check of all 18 sealed rules on cached scores. No parameter selection."""

from pathlib import Path

from ..recovery.budget import archived
from ..recovery.grading import Corpus
from .artifacts import LOCK, locked
from .evaluate import RESULT, artifact, collect
from .paths import BUDGETS, OUT, digest, read, write
from .policy import predict
from .score import Playback, scenario
from .shifted import REPORT, SHIFTS, scores, summarize, translate

EXTRA = OUT / "robustness.json"
TIERS = ("strict", "primary", "matched")


def counts(row):
    return row["ordinary"], row["confusable"]


def check_limits(variant, prior):
    """Hold two original count caps fixed across four views. Never compare to unmeasured alerts."""
    caps = counts(prior)
    passing = [
        all(a <= b for a, b in zip(counts(row), caps, strict=True)) for row in variant["alerts"]
    ]
    return {
        "within_caps": passing,
        "within_three": [
            ok and row["unmatched"] <= prior["unmatched"]
            for ok, row in zip(passing, variant["alerts"], strict=True)
        ],
    }


def compare(a, b):
    return [
        [
            x["accepted"] - y["accepted"],
            x["ordinary"] - y["ordinary"],
            x["confusable"] - y["confusable"],
        ]
        for x, y in zip(a["alerts"], b["alerts"], strict=True)
    ]


def main():
    baseline = read(RESULT)
    known = read(REPORT)
    assert baseline["lock"] == digest(LOCK) and known["source"] == digest(RESULT)
    rules = locked()["settings"]
    assert len(rules) == 18 and {r["name"] for r in rules} == {known["name"]}
    d = Corpus("test")
    w = scenario(d.lens, archived(d) + 1.0)
    cases = {}
    for c in rules:
        label = ("fast" if c["hop"] == 20 else "slow") + "-" + c["tier"]
        original = read(artifact(10, c["ms"], label))
        ref = baseline["results"]["10"][str(c["ms"])][label]
        assert c == ref["setting"] and original["stats"] == ref["stats"]
        cases[c["ms"], c["tier"], c["hop"]] = [original]
    for phase in SHIFTS:
        z = scores(phase)
        for hop in (20, 80):
            clock = translate(Playback("test", z, hop), phase)
            for cfg in rules:
                if cfg["hop"] != hop:
                    continue
                signal = predict(clock, cfg, False)
                record = collect(clock, signal, cfg, w[:: hop // 20], 10)
                store = cases[cfg["ms"], cfg["tier"], hop]
                for a, b in zip(store[0]["words"], record["words"], strict=True):
                    assert all(a[k] == b[k] for k in ("clip", "index", "label", "word"))
                    assert all(a[k] + phase == b[k] for k in ("a", "b", "p"))
                store.append(record)
            del clock
        del z
        print("Scored all development rules with leading silence in ms", phase, flush=True)

    results = {}
    for m in BUDGETS:
        out = results[m] = {}
        caps = baseline["results"]["10"][str(m)]["prior"]["stats"]
        for tier in TIERS:
            row = out[tier] = {}
            for hop, name in ((20, "fast"), (80, "slow")):
                choice = summarize(cases[m, tier, hop])
                if tier == "primary":
                    assert choice == known["results"]["10"][str(m)][name]
                row[name] = {**choice, **check_limits(choice, caps)}
            row["change"] = compare(row["fast"], row["slow"])
            print(m, tier, row["fast"]["within_caps"], row["change"])
    write(
        EXTRA,
        {
            "lock": digest(LOCK),
            "shifted": digest(REPORT),
            "code": digest(Path(__file__)),
            "grid": 10,
            "offsets": known["offsets"],
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
