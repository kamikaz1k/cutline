"""Secondary accuracy, interruption and streaming checks. All settings stay frozen."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..recovery.evaluate import resample
from ..student.fresh_score import GRADES, grade, labels, stability, stats
from ..student.playlists import FRESH
from ..student.shared import BUDGETS
from .common import PREV, publish, read, sha, write
from .evaluate import locked, lockfile
from .package import TAGS
from .validate import SETS, VALID, path, payload, read_verified, rule_key, rules

EDITORS = ("app", "common")
BASELINE = {100: "rapid", 250: "rapid", 500: "staged"}
TARGETS = dict(zip(SETS, (22, 77, 41, 0, 0, 22), strict=True))


def ground_truth(tag):
    data = labels(tag) if tag != "mfa" else read(PREV / "fresh/checks/labels.json")
    waves = [r for r in read(FRESH / (tag + ".json")) if r["shift"] == 0]
    for r, w in zip(data, waves, strict=True):
        assert all(r[k] == w[k] for k in ("id", "samples", "sha256"))
    assert sum(len(r["events"]) for r in data) == TARGETS[tag]
    return data


def previous(tag, ms, mode):
    file = GRADES / f"{BASELINE[ms]}-{tag}-{ms}-{mode}.json"
    obj = read(file)
    assert obj["stats"]["n"] == TARGETS[tag]
    return obj


def paired(a, b):
    """Compare the same words twice and resample the groups, not the word instances."""
    alerts = defaultdict(lambda: np.zeros(3))
    words = defaultdict(lambda: np.zeros(2))
    added = lost = 0
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in ("id", "group", "samples", "shift"))
        group = y["group"]
        alerts[group] += [
            y["samples"] / 57600000,
            len(y["extra"]) - len(x["extra"]),
            (y["outside"] - x["outside"]) / 1000,
        ]
        for w, z in zip(x["words"], y["words"], strict=True):
            assert all(w[k] == z[k] for k in ("id", "index", "a", "p", "b"))
            gain = z["accepted"] - w["accepted"]
            added += int(gain > 0)
            lost += int(gain < 0)
            words[group] += [1, 100 * gain]
    return {
        "added": added,
        "lost": lost,
        "alerts": resample(alerts, ["extraPH", "outsideSecH"], 882814),
        "targets": resample(words, ["passPP"], 72833) if words else {},
    }


def groups(data, outputs, tag, live=False):
    phases = (0,) if live or tag not in SETS[:2] else (0, 20, 40, 60)
    result = []
    for phase in phases:
        records = [entry for entry in outputs if entry["shift"] == phase]
        pairs = list(zip(data, records, strict=True))
        assert all(
            r["id"] == t["id"] and r["samples"] + phase * 16 == t["samples"]
            for r, t in pairs
        )
        result.append(pairs)
    assert sum(map(len, result)) == len(outputs)
    return result


def edited(pairs, c, mode, alt=False):
    return [grade(r, payload(t, c), "student", c["ms"], mode, alt) for r, t in pairs]


def compare_stream(pairs, live_pairs, base, c, mode):
    def event_list(pairs):
        return [
            [(e["label"], e["time"]) for e in rec["events"][rule_key(c)]]
            for _, rec in pairs
        ]

    left, right = event_list(pairs), event_list(live_pairs)
    clips = edited(live_pairs, c, mode)
    return {
        "changedAlerts": sum(x != y for x, y in zip(left, right, strict=True)),
        "changedEdits": sum(
            r["cuts"] != t["cuts"] for r, t in zip(base, clips, strict=True)
        ),
        "changedWords": sum(
            w["accepted"] != y["accepted"]
            for r, t in zip(base, clips, strict=True)
            for w, y in zip(r["words"], t["words"], strict=True)
        ),
        "stats": stats(clips),
    }


def assess(tag, sets, ctrl, c, mode, live=None):
    first = edited(sets[0], c, mode)
    rates = stats(first)
    old = ctrl["stats"]
    assert all(rates[k] == old[k] for k in ("n", "recordings", "groups", "hours"))
    diff = paired(ctrl["clips"], first)
    assert rates["accepted"] - old["accepted"] == diff["added"] - diff["lost"]
    result = {"stats": rates, "paired": diff, "within": rates["extra"] <= old["extra"]}
    if len(sets) > 1:
        all_shifts = [first] + [edited(p, c, mode) for p in sets[1:]]
        result["stability"] = stability(all_shifts)
    if tag in ("long", "mfa"):
        result["realigned"] = stats(edited(sets[0], c, mode, True))
    if live is not None and c["tier"] == "primary":
        result["stream"] = compare_stream(sets[0], live[0], first, c, mode)
    return result


def selected(doc):
    return [
        t
        for t in TAGS
        if any(
            t == r["name"] and r["tier"] == "primary"
            for r in doc["selected"]["per_depth"]
        )
    ]


def compute(tags, sets, require_live=True):
    doc = locked()
    tags = tags or selected(doc)
    complete = (
        set(tags) >= set(selected(doc)) and set(sets) == set(SETS) and require_live
    )
    hashes = {
        str(file): sha(file)
        for file in (
            lockfile(),
            Path(__file__),
            Path("detection/student/fresh_score.py"),
            Path("docs/DEPTH_VALIDATION.md"),
        )
    }
    refs = {}
    rows = []
    for tag in sets:
        data = ground_truth(tag)
        old = {
            (ms, mode): previous(tag, ms, mode) for ms in BUDGETS for mode in EDITORS
        }
        for (ms, mode), record in old.items():
            f = GRADES / f"{BASELINE[ms]}-{tag}-{ms}-{mode}.json"
            hashes[str(f)] = sha(f)
            refs[f"{tag}-{ms}-{mode}"] = {
                k: v
                for k, v in record.items()
                if k in ("stats", "stability", "realigned")
            }
        for name in tags:
            pairs = groups(data, read_verified(name, tag), tag)
            file = path(name, tag)
            hashes[str(file)] = sha(file)
            live = None
            if tag in SETS[:2] and require_live:
                live = groups(data, read_verified(name, tag, True), tag, True)
                file = path(name, tag, True)
                hashes[str(file)] = sha(file)
            for cfg in rules(doc, name).values():
                ms = cfg["ms"]
                record = {
                    "tag": name,
                    "set": tag,
                    "ms": ms,
                    "tier": cfg["tier"],
                    "selected": cfg in doc["selected"]["per_depth"],
                }
                for mode in EDITORS:
                    record[mode] = assess(tag, pairs, old[ms, mode], cfg, mode, live)
                rows.append(record)
                if cfg["tier"] == "primary":
                    r = record["app"]
                    print(
                        tag,
                        name,
                        ms,
                        r["stats"]["accepted"],
                        r["stats"]["extra"],
                        "selected" if record["selected"] else "-",
                        r.get("stream", {}).get("changedWords", ""),
                        flush=True,
                    )
        if complete:
            publish(extra_grade=SETS.index(tag) + 1)
    if complete:
        out = {"hashes": hashes, "rows": rows, "controls": refs}
        assert sum(
            r["selected"] and r["tier"] == "primary" and not r["tag"].endswith("-half")
            for r in rows
        ) == 4 * 3 * len(SETS)
        write(VALID / "summary.json", out)
        publish(extra_finished=1)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="*")
    p.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    p.add_argument("--batch-only", action="store_true")
    a = p.parse_args()
    compute(a.tags, a.sets, not a.batch_only)
