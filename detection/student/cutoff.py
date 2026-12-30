"""Secondary check of the locked Earlybird gate using only development controls.

No gradient updates or changes to any detector. Keep the historical comparison
and its primary/strict settings separate from the new distillation study.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..recovery import decision
from ..recovery.calibrate import LOCK as RECOVERY_LOCK
from ..recovery.calibrate import locked
from ..recovery.common import OUT
from ..recovery.observations import clocks, inputs, verify
from ..recovery.predict import scores
from .evaluate import CAPS, TIERS
from .shared import BUDGETS, ROOT, digest, read, write

DIR = ROOT / "cutoff"
PROTOCOL = Path("docs/COMPACT_CUTOFF_PROTOCOL.md")
LOCK = DIR / "control-only.json"
STAMP = DIR / "control-only.sha256"
NET = {100: "direct-06", 250: "direct-12", 500: "direct-06"}
GROUP = ("ordinary", "confusable")


def pins():
    source = [
        PROTOCOL,
        RECOVERY_LOCK,
        OUT / "dev/receipt.json",
        Path(__file__),
        Path(decision.__file__),
        Path(__file__).with_name("evaluate.py"),
    ]
    source.extend(OUT / "dev" / f"{name}.json" for name in sorted(set(NET.values())))
    return {str(path): digest(path) for path in source}


def original(ms):
    (c,) = (
        r
        for r in locked()["settings"]
        if r["ms"] == ms and r["tier"] == "matched" and r["kind"] == "direct"
    )
    assert c["original"] is None and c["net"] == NET[ms]
    return c


def tighten(values, classes, owners, off, groups, threshold, limits):
    """Reject target inputs. Raise the cutoff only if the existing rule exceeds a cap."""
    assert np.isin(groups, [0, 1]).all() and set(groups.tolist()) == {0, 1}
    assert len(values) == len(classes) == len(owners) and len(groups) == len(off)
    assert np.isfinite(values).all()
    assert np.all(owners[off] == np.arange(len(off)))
    assert np.all((classes >= 1) & (classes <= 5))
    idx = np.flatnonzero(values >= threshold)

    def count(level):
        active = np.flatnonzero(values >= level)
        signals = decision.select(classes[active], active, owners, off)
        return tuple(
            sum(len(ev) for i, ev in signals.items() if groups[i] == g) for g in (0, 1)
        )

    before = count(threshold)
    raised = [threshold]
    for g, cap in enumerate(limits):
        if before[g] > cap:
            cutoff = decision.bounded(
                values[idx], classes[idx], idx, owners, groups, int(cap), g
            )
            # The gate scores are float32. Resolve any midpoint that rounds
            # back down to the excluded value before testing a count.
            f = values.dtype.type(cutoff)
            if f < cutoff:
                f = np.nextafter(f, values.dtype.type(np.inf))
            raised.append(float(f))
    new = max(raised)
    after = count(new)
    assert all(
        0 <= x <= min(prev, cap)
        for x, prev, cap in zip(after, before, limits, strict=True)
    )
    return {
        "before": list(before),
        "after": list(after),
        "limits": list(limits),
        "threshold": new,
    }


def calibrate():
    DIR.mkdir(exist_ok=True, parents=True)
    rows = inputs("dev")
    lens, full_off = clocks(rows)
    selected = np.array([i for i, r in enumerate(rows) if r["kind"] in GROUP], np.int32)
    assert all(not rows[i]["times"] for i in selected)
    lengths = lens[selected]
    offset = np.cumsum(lengths) - lengths
    groups = np.array([GROUP.index(rows[i]["kind"]) for i in selected], np.int8)
    owner = np.repeat(np.arange(len(groups), dtype=np.int32), lengths)
    take = np.repeat([r["kind"] in GROUP for r in rows], lens)
    assert np.array_equal(np.flatnonzero(take)[offset], full_off[selected])
    data = SimpleNamespace(
        m=verify("dev", rows)["m"][take], off=offset, kind=groups, owners=owner
    )
    result = {"source": pins(), "clips": np.bincount(groups).tolist(), "settings": {}}
    for ms in BUDGETS:
        old = original(ms)
        second = scores("dev", old["net"])[take]
        a, b = decision.branches(data.m, second, offset, ms)
        mat = decision.adjusted(
            decision.combine_evidence(a, b[old["shape"]], old["mix"]), old["penalty"]
        )
        value, classes = decision.reduce_scores(mat)
        choices = {}
        for tier in TIERS:
            c = tighten(
                value, classes, owner, offset, groups, old["threshold"], CAPS[ms][tier]
            )
            assert c["before"] == [old["dev"][k] for k in GROUP]
            fired = decision.apply(data, second, old | {"threshold": c["threshold"]})
            assert [
                sum(len(x) for i, x in fired.items() if groups[i] == k) for k in (0, 1)
            ] == c["after"]
            choices[tier] = c
            print(ms, tier, c["before"], c["after"], c["threshold"])
        assert (
            old["threshold"]
            <= choices["primary"]["threshold"]
            <= choices["strict"]["threshold"]
        )
        result["settings"][str(ms)] = choices
    if LOCK.exists() or STAMP.exists():
        assert frozen() == result
    else:
        write(LOCK, result)
        STAMP.write_text(digest(LOCK) + "\n")
        assert frozen() == result
    print("Frozen", digest(LOCK))


def frozen():
    assert STAMP.read_text().strip() == digest(LOCK)
    obj = read(LOCK)
    assert obj["source"] == pins()
    assert set(obj["settings"]) == {str(k) for k in BUDGETS}
    for ms in BUDGETS:
        c = obj["settings"][str(ms)]
        assert set(c) == set(TIERS)
        for tier in TIERS:
            assert c[tier]["limits"] == list(CAPS[ms][tier])
            assert c[tier]["threshold"] >= original(ms)["threshold"]
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "verify"])
    if p.parse_args().stage == "dev":
        calibrate()
    else:
        frozen()
        print("Verified control-only cutoff file", digest(LOCK))
