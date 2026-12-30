"""Development-only decision selection with caps on two separate control sets."""

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .common import BUDGETS, OUT, PRIMARY, publish
from .decision import CAPS, adjusted, apply, cutoffs, events, proposals
from .grading import Corpus, adaptive
from .predict import CANDIDATES, scores, weights

ROOT = OUT / "calibration"
LOCK = OUT / "lock.json"
TIERS = (*CAPS, "preserve")
PENALTIES = (0.0, 1.0, 2.0)
CODES = ("decision.py", "calibrate.py", "grading.py", "native.py", "step.c")


def utility(s):
    """Reward recoveries, then through-end protection, and charge leakage and stray edits."""
    return (
        -s["open"]
        + 0.70 * s["accepted"]
        - s["pastMS"] / 500
        - s["extraMS"] / 2500
        - (s["ordinaryMS"] + s["confusableMS"]) / 1500
        - s["unmatched"] * 0.4
    )


def rank(entry):
    s = entry["dev"]
    return (utility(s), -s["open"], s["accepted"], -s["pastMS"], -s["ordinary"], -s["confusable"])


def recipe():
    return {f: digest(Path(__file__).with_name(f)) for f in CODES} | {
        "primary": digest(PRIMARY),
        "dev": digest(OUT / "dev" / "receipt.json"),
    }


def evaluate(d, name, ref, verbose=False):
    assert d.split == "dev"
    dest = ROOT / ((name or "base") + ".json")
    source = recipe() | {"model": digest(weights(name)) if name else None}
    if dest.exists():
        rec = read(dest)
        if rec["source"] == source:
            return rec["trials"]
        if LOCK.exists():
            raise ValueError("Settings already frozen")
    progress = []
    second = scores("dev", name) if name else None
    for ms in BUDGETS:
        profile = adaptive(ms)
        old = ref["adaptive"][str(ms)]
        memo = {}
        for idx, p, m, shape, mix in proposals(d, second, ms):
            for penalty in PENALTIES:
                mat = adjusted(m, penalty)
                limits = cutoffs(d, idx, mat, old["ordinary"], old["confusable"])
                for tier, cut in limits.items():
                    if tier == "preserve" and not name:
                        continue
                    assert cut > 0 and np.isfinite(cut)
                    original = profile["rule"]["threshold"] if tier == "preserve" else None
                    alerts = events(p, mat, idx, d.owners, d.off, cut, original)
                    key = tuple((i, c, t) for i, hits in alerts.items() for c, t in hits)
                    if key not in memo:
                        memo[key] = d.playback(alerts, ms, profile["extension"])["stats"]
                    stats = memo[key]
                    cap = CAPS.get(tier, (old["ordinary"], old["confusable"]))
                    assert stats["ordinary"] <= min(cap[0], old["ordinary"])
                    assert stats["confusable"] <= min(cap[1], old["confusable"])
                    progress.append(
                        {
                            "net": name,
                            "ms": ms,
                            "shape": shape,
                            "mix": mix,
                            "penalty": penalty,
                            "tier": tier,
                            "threshold": cut,
                            "original": original,
                            "dev": stats,
                        }
                    )
        if verbose:
            for tier in TIERS:
                eligible = [r for r in progress if r["tier"] == tier and r["ms"] == ms]
                if eligible:
                    show(max(eligible, key=rank))
    write(dest, {"source": source, "trials": progress})
    return progress


def show(r):
    s = r["dev"]
    print(
        r["ms"],
        r["tier"],
        r["net"],
        r["shape"],
        r["mix"],
        r["penalty"],
        "accepted",
        s["accepted"],
        "open",
        s["open"],
        "alerts",
        s["ordinary"],
        s["confusable"],
        "past",
        round(s["pastMS"] / 1000, 2),
        flush=True,
    )


def choices(trials):
    for ms in BUDGETS:
        subset = [r for r in trials if r["ms"] == ms]
        for tier in TIERS:
            valid = [r for r in subset if r["tier"] == tier]
            verifiers = [r for r in valid if r["net"] and not r["net"].startswith("direct")]
            tests = {"verifier": [r for r in verifiers if r["shape"] != "wait"]}
            if tier in ("matched", "adaptive_limit"):
                tests.update(
                    threshold=[r for r in valid if not r["net"] and not r["penalty"]],
                    rebalance=[r for r in valid if not r["net"]],
                    direct=[
                        r
                        for r in valid
                        if r["net"] and r["net"].startswith("direct") and r["shape"] != "wait"
                    ],
                    wait=[r for r in verifiers if r["shape"] == "wait"],
                )
                if tier == "matched":
                    for modality in ("scores", "spectrum", "taps", "all"):
                        tests[modality] = [
                            r for r in tests["verifier"] if r["net"].startswith(modality + "-")
                        ]
            for kind, group in tests.items():
                yield dict(max(group, key=rank), kind=kind)


def reference(d):
    return {
        name: {str(ms): d.baseline(name, ms)["stats"] for ms in BUDGETS}
        for name in ["adaptive", "nemotron"]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--available", action="store_true")
    args = p.parse_args()
    if args.available and args.seal:
        p.error("Need every candidate before locking")
    ROOT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        print("Already frozen", locked()["created"])
        return
    data = Corpus("dev")
    ref = reference(data)
    trials = evaluate(data, None, ref)
    for i, name in enumerate(CANDIDATES, 1):
        if args.available and not (OUT / "dev" / (name + ".json")).exists():
            break
        trials += evaluate(data, name, ref)
        print(name, len(trials), "settings", flush=True)
        publish(calibrating=i)
    if args.available and i <= 5:
        return
    picked = list(choices(trials))
    for r in picked:
        if r["kind"] == "verifier":
            show(r)
    if not args.seal:
        return

    @lru_cache(maxsize=1)
    def predictions(name):
        return scores("dev", name) if name else None

    for r in sorted(picked, key=lambda s: s["net"] or ""):
        events = apply(data, predictions(r["net"]), r)
        result = data.playback(events, r["ms"], adaptive(r["ms"])["extension"], check=True)
        assert result["stats"] == r["dev"]
    lock = {
        "source": recipe(),
        "reference": ref,
        "settings": picked,
        "trials": len(trials),
        "created": time.time(),
        "weights": {k: digest(weights(k)) for k in CANDIDATES},
        "history": {p.name: digest(p) for p in sorted(ROOT.glob("*.json"))},
    }
    write(LOCK, lock)
    (OUT / "lock.sha256").write_text(digest(LOCK) + "\n")
    publish(locked=1, calibrating=0)
    print("Frozen", digest(LOCK), flush=True)


def locked():
    if digest(LOCK) != (OUT / "lock.sha256").read_text().strip():
        raise ValueError("Frozen rule changed")
    info = read(LOCK)
    if info["source"] != recipe():
        raise ValueError("Evaluation code or inputs changed")
    assert all(digest(weights(k)) == sig for k, sig in info["weights"].items())
    return info


if __name__ == "__main__":
    main()
