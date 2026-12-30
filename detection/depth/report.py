"""Verify locked decisions and create a reproducible, numeric comparison for E13."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

from ..student.shared import BUDGETS, LIMITS
from . import DEPTHS
from .calibrate import TIERS
from .common import ROOT, read, sha, write
from .controls import CONTROL, TARGETS
from .evaluate import acceptance, locked, lockfile, result_folder
from .package import STORE, TAGS, depth
from .predict import standalone

PAIRED = Path("artifacts/podcasts/paired")
REFS = {100: "Tuned 20 ms", 250: "Tuned 20 ms", 500: "Original + text"}
SIZE = {
    ms: (PAIRED / ("NemoStream.bin" if ms == 500 else "NemoRapid.bin")).stat().st_size
    for ms in BUDGETS
}
N = 938


def main_rows(data, tier="primary", half=False):
    return sorted(
        (
            r
            for r in data["rows"]
            if r["selected"] and r["tier"] == tier and r["half"] == half
        ),
        key=lambda r: (r["ms"], -r["depth"]),
    )


def passes(row):
    return (
        "match"
        if row["match"]
        else "95%"
        if row["retain"]
        else "within"
        if row["within"]
        else "over"
    )


def limited(rows, ms):
    """Classify each decision against separate no-increase and storage requirements."""
    group = [r for r in rows if r["ms"] == ms and r["bytes"] < SIZE[ms]]
    held = [r for r in group if r["within"]]

    def smallest(req):
        return min((r for r in held if r[req]), key=lambda r: r["bytes"], default=None)

    top = max(held, key=lambda r: (r["stats"]["accepted"], -r["bytes"]), default=None)
    return {
        "smallest": smallest("within"),
        "best": top,
        "retain": smallest("retain"),
        "match": smallest("match"),
    }


def together(rows, tier):
    """No mixing checkpoints across delays. Also require lower storage at every delay."""
    options = []
    for name in sorted({r["tag"] for r in rows}):
        group = sorted(
            (r for r in rows if r["tier"] == tier and r["tag"] == name),
            key=lambda r: r["ms"],
        )
        assert (
            tuple(r["ms"] for r in group) == BUDGETS
            and len({r["bytes"] for r in group}) == 1
        )
        item = {
            "tag": name,
            "bytes": group[0]["bytes"],
            "hits": [r["stats"]["accepted"] for r in group],
            "smaller": all(r["bytes"] < SIZE[r["ms"]] for r in group),
        }
        for k in ("match", "retain", "within"):
            item[k] = all(r[k] for r in group)
        item["within_at"] = [r["ms"] for r in group if r["within"]]
        item["weakest"] = min(
            r["stats"]["accepted"] / LIMITS[r["ms"]][0] for r in group
        )
        options.append(item)
    return sorted(options, key=lambda r: r["bytes"])


def audited(bits):
    doc = locked(bits)
    base = result_folder(bits)
    data = read(base / "summary.json")
    assert data["selection"] == sha(lockfile(bits))
    assert data["controls"] == read(CONTROL)["results"]
    pool = data["rows"]
    assert len(pool) == (90 if bits == 4 else 72)
    assert len({(r["tag"], r["tier"], r["ms"]) for r in pool}) == len(pool)
    for t in TIERS:
        assert Counter((r["depth"], r["ms"]) for r in main_rows(data, t)) == Counter(
            (d, ms) for ms in BUDGETS for d in DEPTHS
        )
    paths = {}
    for row in pool:
        tag, ms = row["tag"], row["ms"]
        file = base / row["file"]
        assert sha(file) == row["sha256"]
        cfg = next(
            c
            for c in doc["settings"]
            if (c["name"], c["ms"], c["tier"])
            == (tag.removesuffix("-half"), ms, row["tier"])
        )
        assert row["selected"] == (cfg in doc["selected"]["per_depth"])
        rec = read(file)
        s = rec["stats"]
        old = data["controls"][str(ms)]["historical"]
        assert row["stats"] == s and all(
            row[k] == v for k, v in acceptance(ms, s).items()
        )
        assert s["accepted"] + s["misses"] + s["matchedShort"] + s["matchedLate"] == N
        assert s["full"] <= s["accepted"] <= s["matched"] <= N
        assert (
            row["change"]["addedPass"] - row["change"]["lostPass"]
            == s["accepted"] - old["accepted"]
        )
        assert row["interval"]["targets"]["groups"] == 34
        assert len(rec["words"]) == N
        assert sum(w["accepted"] for w in rec["words"]) == s["accepted"]
        assert sum(w["full"] for w in rec["words"]) == s["full"]
        assert (
            sum(v["passed"] for v in row["change"]["words"].values()) == s["accepted"]
        )
        assert s["unmatched"] == s["positive"] - s["matched"]
        if tag not in paths:
            model = standalone(tag, bits)
            meta = read(model.with_suffix(".json"))
            assert (
                meta["sha256"] == sha(model)
                and model.stat().st_size == meta["file_bytes"]
            )
            paths[tag] = meta
        assert row["bytes"] == paths[tag]["file_bytes"]
    assert len([r for r in main_rows(data) if r["preferred"]]) == 3
    return data, doc


def distribution_records(bits, data, doc):
    result = []
    for r in data["rows"]:
        ms, tag = r["ms"], r["tag"]
        rule = next(
            o
            for o in doc["settings"]
            if o["name"] == tag.removesuffix("-half")
            and o["tier"] == r["tier"]
            and o["ms"] == ms
        )
        s = r["stats"]
        lo, hi = r["interval"]["targets"]["passPP"]
        ao, bo = r["interval"]["ordinary"]["extraPH"]
        ac, bc = r["interval"]["confusable"]["extraPH"]
        leader, o, c = LIMITS[ms]
        result.append(
            {
                "model": tag,
                "bits": bits,
                "depth": r["depth"],
                "epoch": r["epoch"],
                "half_head": r["half"],
                "bytes": r["bytes"],
                "ms": ms,
                "tier": r["tier"],
                "chosen_for_depth": r["selected"],
                "development_pick": r["preferred"] and not r["half"],
                "one_checkpoint_pick": r["one_model"] and not r["half"],
                "reference": REFS[ms],
                "reference_bytes": SIZE[ms],
                "reference_hits": leader,
                "ordinary_limit": o,
                "similar_limit": c,
                "95pct_floor": TARGETS[ms],
                "within": r["within"],
                "retain_95": r["retain"],
                "match": r["match"],
                "within_if_also_count_unmatched": r["within"]
                and r["change"]["unmatched"] <= 0,
                "hits": s["accepted"],
                "targets": s["n"],
                "whole": s["full"],
                "untouched": s["open"],
                "ordinary": s["ordinary"],
                "similar": s["confusable"],
                "extra_positive": s["unmatched"],
                "no_match": s["misses"],
                "too_late": s["matchedLate"],
                "too_short": s["matchedShort"],
                "gained": r["change"]["addedPass"],
                "lost": r["change"]["lostPass"],
                "net": r["change"]["netPass"],
                "paired_low_pp": lo,
                "paired_high_pp": hi,
                "ordinary_delta_low_ph": ao,
                "ordinary_delta_high_ph": bo,
                "similar_delta_low_ph": ac,
                "similar_delta_high_ph": bc,
                "app_hits": r["sensitivity"]["app"]["accepted"],
                "fixed_hits": r["sensitivity"]["fixed"]["accepted"],
                "common_hits": r["sensitivity"]["common"]["accepted"],
                "dev_hits": rule["dev"]["accepted"],
                "rule": rule["mode"],
                "threshold": rule["threshold"],
                "ordinary_seconds": s["ordinaryMS"] / 1000,
                "similar_seconds": s["confusableMS"] / 1000,
                "outside_on_target_seconds": s["extraMS"] / 1000,
                "audible_after_opening_seconds": s["pastMS"] / 1000,
            }
        )
    return result


def record(path, item, check):
    if check:
        assert read(path) == item, path
    else:
        write(path, item)


def export_catalog(bits, doc, check=False):
    entries = []
    for tag in TAGS:
        for suffix in ("", "-half") if bits == 4 and depth(tag) == 6 else ("",):
            f = standalone(tag + suffix, bits)
            meta = read(f.with_suffix(".json"))
            config = []
            for policy in doc["settings"]:
                if policy["name"] != tag:
                    continue
                config.append(
                    {
                        **{k: v for k, v in policy.items() if k != "dev"},
                        "selected": policy in doc["selected"]["per_depth"],
                    }
                )
            entries.append(
                {
                    "model": tag + suffix,
                    "file": f.name,
                    "metadata": f.with_suffix(".json").name,
                    "sha256": meta["sha256"],
                    "bytes": meta["file_bytes"],
                    "bits": bits,
                    "depth": depth(tag),
                    "rules": config,
                }
            )
    dest = STORE / f"locked-w{bits}.json"
    record(
        dest,
        {
            "source": sha(lockfile(bits)),
            "sample_rate_hz": 16000,
            "channels": 1,
            "hop_ms": 20,
            "lookahead_ms": list(BUDGETS),
            "preferred": doc["selected"]["preferred"],
            "one_file": doc["selected"]["one_model"],
            "entries": entries,
        },
        check,
    )
    return dest


def consolidate(bits=4, check=False):
    data, doc = audited(bits)
    export_catalog(bits, doc, check)
    rows = distribution_records(bits, data, doc)
    dest = ROOT / f"w{bits}" / "comparison.csv"
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    content = stream.getvalue().encode()
    if check:
        assert dest.read_bytes() == content, dest
    else:
        dest.write_bytes(content)
    compact = {}
    for tier in TIERS:
        items = main_rows(data, tier)
        per_delay = {}
        for ms in BUDGETS:
            records = limited(items, ms)
            per_delay[str(ms)] = {k: v and v["tag"] for k, v in records.items()}
        compact[tier] = {"by_delay": per_delay, "single": together(data["rows"], tier)}
    record(
        dest.with_suffix(".json"),
        {
            "source": sha(result_folder(bits) / "summary.json"),
            "csv": sha(dest),
            "decision": compact,
        },
        check,
    )
    print(
        bits,
        "bits",
        doc["selected"]["preferred"],
        doc["selected"]["one_model"],
        flush=True,
    )
    print("Verdict", compact["primary"]["by_delay"])
    for r in main_rows(data):
        s = r["stats"]
        print(
            r["ms"],
            r["tag"],
            s["accepted"],
            s["ordinary"],
            s["confusable"],
            s["unmatched"],
            passes(r),
        )
    return data, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for bits in (4, 16):
        if (result_folder(bits) / "summary.json").exists():
            consolidate(bits, args.check)
