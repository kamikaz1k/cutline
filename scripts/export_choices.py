"""Install aggregate phone comparisons on the existing private dashboard."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/detection/student"
PAGE = ROOT / "scripts/nv_dashboard.html"
START = "/* phone results begin */"
END = "/* phone results end */"
CONTROLS = ("ordinary", "confusable")
TERMS = ("fuck", "fucking", "shit", "bitch", "asshole", "damn")


def pack(report, study=None, speed=None):
    """Allowlist numeric aggregates only. No identifiers or individual transcripts."""
    result = {}
    for name, cells in report["cells"].items():
        tag, ms, mode = name.split("-")
        if mode not in ("app", "common") or tag not in (
            "held",
            "old",
            "other",
            "long",
            "mfa",
            "carryheld",
            "carryother",
            *CONTROLS,
        ):
            continue
        for method, v in cells.items():
            if method not in ("staged", "rapid", "direct", "student"):
                continue
            key = f"{tag}-{ms}-{mode}"
            s = v["stats"]
            if tag in CONTROLS:
                fields = {
                    "extra": s["extra"],
                    "hours": round(s["hours"], 6),
                    "edits": s["edits"],
                    "cut": round(s["outsideMS"] / 1000, 1),
                }
                if "agreedExtra" in s:
                    assert 0 <= s["agreedExtra"] <= s["extra"]
                    fields.update(agreedExtra=s["agreedExtra"])
            else:
                fields = {
                    "n": s["n"],
                    "good": s["accepted"],
                    "open": s["open"],
                    "full": s["full"],
                    "outside": round(s["outsideMS"] / 1000, 1),
                    "extra": s["extra"],
                    "leaked": round(s["pastMS"] / 1000, 1),
                }
                if "prefix" in v:
                    c = v["prefix"]
                    assert s["full"] <= c["cap60"] <= c["cap100"] <= s["accepted"]
                    fields.update(cap60=c["cap60"], cap100=c["cap100"])
                if "stability" in v:
                    fields.update(
                        always=v["stability"]["always"],
                        agree=s["agreed"],
                        agreeHits=s["agreed_hits"],
                    )
                if "realigned" in v:
                    fields.update(
                        realigned=v["realigned"]["accepted"],
                        rate=round(s["extraPH"], 2),
                        hours=round(s["hours"], 6),
                    )
                if "change" in v:
                    fields.update(
                        gained=v["change"]["gains"],
                        lost=v["change"]["losses"],
                        isolated=v["change"]["isolated"],
                    )
                if "raw" in v:
                    fields.update(
                        ordinary=v["raw"]["ordinary"], confusable=v["raw"]["confusable"]
                    )
                if "classes" in v:
                    assert set(v["classes"]) <= set(TERMS)
                    for i, term in enumerate(TERMS):
                        row = v["classes"].get(term, {})
                        fields[f"n{i}"] = row.get("n", 0)
                        fields[f"h{i}"] = row.get("accepted", 0)
                    assert (
                        sum(fields[f"n{i}"] for i in range(len(TERMS))) == fields["n"]
                    )
                    assert (
                        sum(fields[f"h{i}"] for i in range(len(TERMS)))
                        == fields["good"]
                    )
            if tag in (*CONTROLS, "long"):
                fields["secondsPH"] = round(s["outsideSecH"], 4)
                if "unrelated" in v:
                    fields["offTargetCuts"] = v["unrelated"]["cuts"]
                    if "unique" in v["unrelated"]:
                        fields["uniqueCuts"] = v["unrelated"]["unique"]
            assert all(type(x) in (int, float) and x >= 0 for x in fields.values())
            result.setdefault(key, {})[method] = fields
    assert {"staged", "rapid", "direct"} <= set(result["old-500-app"])
    limits = {k: v[1:] for k, v in report["limits"].items()}
    payload = {"cells": result, "limits": limits}
    if study is not None:
        payload["study"] = study
    if speed:
        payload["runtime"] = speed
    if report.get("cutoff"):
        cutoffs = {}
        for ms in ("100", "250", "500"):
            data = report["cutoff"][ms]
            rows = []
            for key in ("original", "primary", "strict"):
                s = data[key]["stats"]
                row = [s["accepted"], s["ordinary"], s["confusable"]]
                assert all(type(i) is int and i >= 0 for i in row)
                rows.append(row)
            cutoffs[ms] = rows
        payload["cutoff"] = cutoffs
    version = int(
        hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:11],
        16,
    )
    return dict(revision=version, **payload)


def render(text, output):
    assert text.count(START) == text.count(END) == 1
    a, rest = text.split(START)
    _, b = rest.split(END)
    data = json.dumps(output, allow_nan=False, separators=(",", ":"), sort_keys=True)
    assert "<" not in data
    return a + START + data + END + b


def main(check=False, publish=False):
    from scripts.listening_burden import attach
    from scripts.student_results import runtime, verified

    report = json.loads((BASE / "phone.json").read_text())
    attach(BASE, report)
    output = pack(report, verified(BASE, report["limits"]), runtime(BASE, report))
    old = PAGE.read_text()
    page = render(old, output)
    if check and old != page:
        raise RuntimeError("Stale phone results on dashboard")
    if not check and old != page:
        tmp = PAGE.with_suffix(".html.partial")
        tmp.write_text(page)
        tmp.replace(PAGE)
    if publish and not check:
        from detection.student.shared import publish as send

        send(revision=output["revision"])
    print("Phone choices", len(output["cells"]), "cells, revision", output["revision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--publish", action="store_true")
    main(**vars(p.parse_args()))
