"""Rebuild the checkable E13 details from the two independent evaluation locks."""

import argparse
from pathlib import Path

from detection.depth.audit import training
from detection.depth.calibrate import file_for
from detection.depth.common import ROOT, read, sha
from detection.depth.controls import TARGETS
from detection.depth.evaluate import lockfile, result_folder
from detection.depth.fresh import SETS
from detection.depth.latency import rows as latency_rows
from detection.depth.package import TAGS, depth, path
from detection.depth.predict import standalone
from detection.depth.profile import GROUPS, previous, targets
from detection.depth.report import (
    BUDGETS,
    REFS,
    SIZE,
    N,
    consolidate,
    main_rows,
    passes,
    together,
)
from detection.depth.times import verified

DOC = Path("docs/DEPTH_TABLES.md")
VALID = ROOT / "validation/summary.json"


def table(header, rows):
    cols = header.split("|")
    lines = ["| " + " | ".join(cols) + " |", "| --- |" + " ---: |" * (len(cols) - 1)]
    for row in rows:
        vals = [str(v) for v in row]
        assert len(vals) == len(cols) and all(
            "|" not in v and "\n" not in v for v in vals
        ), vals
        lines.append("| " + " | ".join(vals) + " |")
    assert len(lines) > 2
    return "\n".join(lines)


def limits(s):
    return f"{s['ordinary']} / {s['confusable']}"


def fmt(vals):
    return " / ".join(map(str, vals))


def interval(v):
    return " to ".join(f"{q:+.1f}" for q in v)


def tag(r):
    return f"{r['depth']} × {r['epoch']}"


def summary(data, tier="primary", half=False):
    def vals(r):
        s = r["stats"]
        ms = r["ms"]
        return [
            ms,
            tag(r),
            f"{r['bytes'] / 1e6:.1f}",
            s["accepted"],
            f"{s['accepted'] / N:.1%}",
            s["full"],
            s["open"],
            limits(s),
            s["unmatched"],
            f"{r['change']['netPass']:+d}",
            passes(r),
        ]

    return table(
        "ms|Layers × pass|MB|In time|Rate|Whole|Untouched|Alerts|Extra|Net|Limits",
        (vals(r) for r in main_rows(data, tier, half)),
    )


def one_file(data, doc, tier="primary"):
    pick = doc["selected"]["one_model"]

    def row(model):
        name = model["tag"]
        results = [
            next(
                r
                for r in data["rows"]
                if r["tag"] == name and r["tier"] == tier and r["ms"] == ms
            )
            for ms in BUDGETS
        ]

        def cell(r):
            return f"{r['stats']['accepted']} · {limits(r['stats'])}" + (
                " ↑" if not r["within"] else ""
            )

        return [
            name + (" ★" if name == pick and tier == "primary" else ""),
            f"{model['bytes'] / 1e6:.1f}",
            *[cell(r) for r in results],
            passes(model),
            "yes" if model["smaller"] else "no",
        ]

    return table(
        "Checkpoint|MB|100 ms|250 ms|500 ms|All limits|Smaller at all delays",
        (row(item) for item in together(data["rows"], tier)),
    )


def precision(fp):
    path = result_folder(16) / "same-rules/summary.json"
    paired = read(path)
    assert paired["source"] == sha(lockfile(4)) and paired["selection"] == sha(
        lockfile(16)
    )
    pairs = sorted(
        [r for r in paired["pairs"] if r["selected"]],
        key=lambda r: (r["ms"], -depth(r["tag"])),
    )
    assert len(pairs) == 12
    for r in pairs:
        assert r["sha256"] == sha(path.parent / r["file"])

    def describe(r):
        old, new = r["old"], r["new"]
        return [
            r["ms"],
            r["tag"],
            old["accepted"],
            new["accepted"],
            f"{r['change']['netPass']:+d}",
            limits(old),
            limits(new),
            r["changedAlertClips"],
        ]

    return [
        "## Separating weight precision from depth",
        "These are secondary comparisons. The first keeps the original 4-bit choices and replays the same checkpoints with FP16 encoder weights. A changed clip has a different sequence of alert classes or times. A cutoff chosen for one precision can perform poorly at the other.",
        table(
            "ms|Model|4-bit|FP16|Net|4-bit alerts|FP16 alerts|Changed clips",
            map(describe, pairs),
        ),
        "### FP16 with its own calibration",
        "Same development search and independent lock. A file larger than the original at that delay has no size advantage. The 24-layer reference uses different precision at the shorter and longer delays.",
        summary(fp),
    ]


def timing(data):
    ref = data["controls"]
    rows = []
    for ms in BUDGETS:
        base = ref[str(ms)]
        rows.append(
            [
                ms,
                REFS[ms],
                base["historical"]["accepted"],
                base["fixed"]["accepted"] if base["fixed"] else "—",
                base["common"]["accepted"],
                base["app"]["accepted"],
            ]
        )
        for r in main_rows(data):
            if r["ms"] == ms:
                rows.append(
                    [
                        ms,
                        tag(r),
                        r["stats"]["accepted"],
                        *[
                            r["sensitivity"][k]["accepted"]
                            for k in ("fixed", "common", "app")
                        ],
                    ]
                )
    return table("ms|Model|Archived|16 / 8|8 for all|Podcast", rows)


def paired(data):
    def vals(r):
        a = r["interval"]
        diff = r["change"]
        assert diff["netPass"] == diff["addedPass"] - diff["lostPass"]
        return [
            r["ms"],
            tag(r),
            diff["addedPass"],
            diff["lostPass"],
            f"{100 * diff['netPass'] / N:+.1f}",
            interval(a["targets"]["passPP"]),
            interval(a["ordinary"]["extraPH"]),
            interval(a["confusable"]["extraPH"]),
        ]

    return table(
        "ms|Layers × pass|Gained|Lost|Δ pp|95% interval, pp|Ordinary Δ / h|Similar Δ / h",
        map(vals, main_rows(data)),
    )


def misses(data):
    def vals(r):
        s = r["stats"]
        return [
            r["ms"],
            tag(r),
            s["misses"],
            s["matchedLate"],
            s["matchedShort"],
            N - s["accepted"],
            f"{s['pastMS'] / 1000:.1f}",
            f"{(s['ordinaryMS'] + s['confusableMS']) / 1000:.1f}",
        ]

    return table(
        "ms|Layers × pass|No match|Late|Short|Total missed|Audible tail, s|Control cuts, s",
        map(vals, main_rows(data)),
    )


def listening_costs(data):
    rows = []
    for ms in BUDGETS:
        options = [(REFS[ms], data["controls"][str(ms)]["historical"])]
        options.extend((tag(r), r["stats"]) for r in main_rows(data) if r["ms"] == ms)
        for name, s in options:
            rows.append(
                [
                    ms,
                    name,
                    *[
                        f"{s[k] / 1000:.1f}"
                        for k in ("ordinaryMS", "confusableMS", "extraMS", "pastMS")
                    ],
                    str(s["ordinaryCuts"]) + " / " + str(s["confusableCuts"]),
                ]
            )
    return table(
        "ms|Detector|Ordinary, s|Similar, s|Outside, s|Exposed, s|Control edits", rows
    )


def storage_delta(data, fresh):
    """Pair decisions in both six-layer exports before interpreting a size saving."""
    main = []
    secondary = []
    for r in main_rows(data, half=True):
        tag, ms = r["tag"].removesuffix("-half"), r["ms"]
        (prior,) = [q for q in main_rows(data) if q["tag"] == tag and q["ms"] == ms]
        a, b = [read(result_folder() / item["file"]) for item in (prior, r)]
        clips = [{c["clip"]: c for c in rec["clips"]} for rec in (a, b)]

        def changes(key, clips=clips):
            x, y = clips
            return sum(
                x.get(i, {}).get(key, []) != y.get(i, {}).get(key, [])
                for i in x.keys() | y.keys()
            )

        changed = 0
        for x, y in zip(a["words"], b["words"], strict=True):
            assert all(x[k] == y[k] for k in ("clip", "index", "label", "a", "b", "p"))
            changed += x["accepted"] != y["accepted"]
        main.append(
            [
                ms,
                tag,
                changes("signals"),
                changes("edits"),
                changed,
                limits(a["stats"]),
                limits(b["stats"]),
            ]
        )
        for name in (tag, r["tag"]):
            recordings = {
                e["set"]: e["app"]
                for e in fresh["rows"]
                if e["tier"] == "primary" and e["tag"] == name and e["ms"] == ms
            }
            assert set(recordings) == set(SETS)
            secondary.append(
                [
                    ms,
                    name,
                    fmt(
                        recordings[t]["stats"]["accepted"]
                        for t in ("held", "other", "mfa", "long")
                    ),
                    fmt(
                        recordings[t]["stats"]["extra"]
                        for t in ("ordinary", "confusable", "long")
                    ),
                    sum(
                        recordings[t]["stream"]["changedWords"]
                        for t in ("held", "other")
                    ),
                ]
            )
    assert len(main) == 3 and len(secondary) == 6
    return [
        "Changed triggers and edited spans are counts of clips that differ between the two files. Changed outcomes are words that gained or lost timely coverage. Both files use the same thresholds.",
        table(
            "ms|Checkpoint|Trigger changes|Edit changes|Word changes|Standard alerts|Smaller alerts",
            main,
        ),
        "We also replayed the smaller file on the additional recordings after seeing the main six-layer results. Counts below use advance podcast edits. Four coverage columns are combined as known / other / interview / continuous. Alerts are ordinary / soundalike / continuous. Stream drift counts word outcomes changed by one-step processing versus batched inference on 99 short podcast targets for that file.",
        table("ms|File|Timely|Extra alerts|Stream drift", secondary),
    ]


def missed_leader(data):
    audit = read(result_folder() / "misses.json")
    assert audit["selection"] == sha(lockfile(4))
    assert audit["summary"] == sha(result_folder() / "summary.json")
    rows = []
    routes = []
    by_label = []
    for r in main_rows(data):
        item = next(
            x for x in audit["rows"] if (x["tag"], x["ms"]) == (r["tag"], r["ms"])
        )
        lost = item["lost"]
        assert sum(lost.values()) == r["change"]["lostPass"]
        remaining = sum(lost.get(k, 0) for k in ("outscored", "cooldown", "assigned"))
        rows.append(
            [
                r["ms"],
                tag(r),
                sum(lost.values()),
                lost.get("below", 0),
                lost.get("late", 0),
                lost.get("short", 0),
                remaining,
                r["stats"]["matched"],
            ]
        )
        if r["ms"] == 500:
            for name, key in [("Original", "reference"), (tag(r), "student")]:
                if name == "Original" and by_label:
                    continue
                stats = item[key]
                by_label.append(
                    [
                        name,
                        *[
                            f"{h} · {o}/{c}"
                            for h, o, c in zip(
                                stats["accepted"],
                                stats["ordinary"],
                                stats["confusable"],
                                strict=True,
                            )
                        ],
                    ]
                )
            direct = item["routes"]["direct"]
            again = item["routes"]["recheck"]
            assert sum(direct.values()) == 726 and sum(again.values()) == 15
            routes.append(
                [
                    tag(r),
                    direct.get("timely", 0),
                    again.get("timely", 0),
                    r["change"]["addedPass"],
                    r["stats"]["accepted"],
                ]
            )
    return [
        "### Words the earlier leader caught",
        "Lost is the subset the earlier model covered in time. Below means the relevant score never crossed the chosen threshold in the matching window. Other includes a competing class, a trigger suppressed during the cooldown, or an alert already assigned to a nearby word. The last column counts all correct-class matches out of 938, including late or short ones. It bounds what perfect edit timing could achieve with the existing alerts.",
        table("ms|Layers × pass|Lost|Below|Late|Short|Other|Match ceiling", rows),
        "At 500 ms the original sound checks provided 726 direct and 15 confirmed timely catches. The transcript fallback contributed no additional timely catch on this benchmark. The last two columns show timely student additions and total catches.",
        table("Layers × pass|Kept direct / 726|Kept confirmed / 15|New|Total", routes),
        "### Which classes cost alerts at 500 ms?",
        "Each cell shows timely mutes, then ordinary / soundalike alerts for that class. Alert limits apply across all five classes. The two F forms share one class.",
        table("Model|F (509)|S (295)|B (45)|A (11)|D (78)", by_label),
    ]


def words(data):
    fields = [
        ("fucking", "F…ing", 317),
        ("fuck", "F…", 192),
        ("shit", "S…", 295),
        ("damn", "D…", 78),
        ("bitch", "B…", 45),
        ("asshole", "A…", 11),
    ]

    def row(r):
        by = r["change"]["words"]
        assert all(by[k]["n"] == n for k, _, n in fields)
        diff = [by[k]["passed"] - by[k]["original"] for k, _, _ in fields]
        assert sum(diff) == r["change"]["netPass"]
        return [r["ms"], tag(r), *[f"{v:+d}" for v in diff], f"{sum(diff):+d}"]

    return table(
        "ms|Layers × pass|"
        + "|".join(f"{word} ({n})" for k, word, n in fields)
        + "|Net",
        map(row, main_rows(data)),
    )


def training_rows(worker, doc, bits):
    choice = doc["selected"]["per_depth"]

    def row(name):
        n, epoch = depth(name), int(name[-2:])
        e = next(r for r in worker["epochs"] if r["depth"] == n and r["epoch"] == epoch)
        settings = [
            r for r in read(file_for(name, bits))["settings"] if r["tier"] == "primary"
        ]
        assert len(settings) == 3
        return [
            name,
            f"{e['loss']:.4f}",
            f"{e['seconds']:.1f}",
            *[
                (str(r["dev"]["accepted"]) + (" ★" if r in choice else ""))
                for r in settings
            ],
            fmt(r["dev"]["open"] for r in settings),
        ]

    return table(
        "Model|Training loss|Epoch, s|100 ms|250 ms|500 ms|Untouched by delay",
        map(row, TAGS),
    )


def weights(worker):
    rows = []
    for n in sorted({depth(t) for t in TAGS}, reverse=True):
        enc = worker["parameters"][str(n)]
        sizes = []
        for b in (4, 16):
            paths = [path(t, b) for t in TAGS if depth(t) == n]
            first, last = [read(p.with_suffix(".json")) for p in paths]
            assert first["weight_bytes"] == last["weight_bytes"]
            weights = first["weight_bytes"]
            assert weights["frontend"] == 2 * 4_596_736
            assert weights["classifier"] == 4 * (enc["head"] + 10_240)
            if b == 16:
                assert weights["encoder"] == 2 * enc["encoder"]
            sizes.append(first["file_bytes"] / 1e6)
        trained = enc["encoder"] + enc["head"]
        elapsed = sum(r["seconds"] for r in worker["epochs"] if r["depth"] == n)
        rows.append(
            [
                n,
                f"{trained / 1e6:.1f}",
                f"{(trained + 4_596_736) / 1e6:.1f}",
                *(f"{size:.1f}" for size in sizes),
                f"{elapsed / 60:.1f}",
            ]
        )
    return table(
        "Layers|Jointly trained, M|Total parameters, M|4-bit MB|FP16 MB|Training min",
        rows,
    )


def block_bytes(width):
    """24 dense squares, quantized by 64, plus 23 full-width FP16 vectors."""
    assert width > 0 and width % 64 == 0
    return 24 * width * width // 64 * 36 + 23 * 2 * width


def projected_sizes():
    # The new input projection keeps the original 1,024-channel front end.
    compact = read(standalone("d06-e08-half").with_suffix(".json"))
    weights = compact["weight_bytes"]
    rows = []
    for n in (6, 8, 12, 16):
        record = read(path(f"d{n:02d}-e08").with_suffix(".json"))
        actual = record["weight_bytes"]
        assert actual["encoder"] == n * block_bytes(1024)
        assert weights["frontend"] == actual["frontend"]
        assert 2 * weights["classifier"] == actual["classifier"]
        header = record["file_bytes"] - sum(actual.values())

        def model(d, layers=n, overhead=header):
            projection = 2 * d * 1025 if d < 1024 else 0
            classifier = weights["classifier"] - 2 * 5 * (192 + 2) * (1024 - d)
            return (
                weights["frontend"]
                + projection
                + layers * block_bytes(d)
                + classifier
                + overhead
            )

        if n == 6:
            assert abs(model(1024) - compact["file_bytes"]) < 100
        rows.append([n, *[f"{model(w) / 1e6:.1f}" for w in (320, 384, 448, 512)]])
    return table("Layers|Width 320|384|448|512", rows)


def runtime():
    rows = []
    base = ROOT / "w4/stream"
    files = sorted(base.glob("*-mix.json"))
    assert (base / "teacher-mix.json") in files
    for file in files:
        record = read(file)
        t = record["stats"]
        assert record["trace"] == sha(file.with_suffix(".npz"))
        name = file.stem.removesuffix("-mix")
        if name != "teacher":
            assert record["stamp"]["selection"] == sha(lockfile(4))
        rows.append(
            [
                name,
                f"{t['throughput']:.2f}×",
                f"{t['step']['mean']:.2f}",
                f"{t['step']['p95']:.2f}",
                f"{t['full']['p95']:.2f}",
                f"{t['partial']['p95']:.2f}",
                t["slow"],
                f"{t['wait']['p95']:.2f}",
                f"{t['peak'] / 1e6:.1f}",
            ]
        )
    return table(
        "Checkpoint|Playback|Mean ms|p95 ms|Full p95|Light p95|Over 20 ms|Queue p95|MLX peak MB",
        rows,
    )


def reference_speeds():
    rows = [
        [title, engine, hop, n, f"{active:.2f}", f"{speed:.2f}×"]
        for title, engine, hop, n, active, speed in previous()
    ]
    return table(
        "Prior implementation|Engine|Packet ms|Packets|Active s|Playback", rows
    )


def profile_speeds(profiles):
    rows = []
    for name in targets():
        data = profiles[name]
        t = data["timing"]
        assert t["step"]["n"] == 25216 and t["audio"] == 431.42
        changes = data["alert_changes"]
        assert (changes is None) == (name == "teacher")
        rows.append(
            [
                name,
                f"{t['active']:.2f}",
                f"{t['speed']:.2f}×",
                *[f"{t['step'][k]:.2f}" for k in ("p50", "p95", "p99")],
                t["over"],
                f"{t['peak_wait']:.2f}",
                fmt(changes[str(m)] for m in BUDGETS) if changes else "—",
            ]
        )
    return table(
        "MLX model|Active s|Playback|p50 ms|p95 ms|p99 ms|Over 20 ms|Max delay ms|Alert changes",
        rows,
    )


def divergence(fresh, profiles):
    rows = []
    for name in targets()[1:]:
        checks = profiles[name]["differences"]
        for group in GROUPS:
            for ms in BUDGETS:
                expected = next(
                    r["app"]["stream"]["changedAlerts"]
                    for r in fresh["rows"]
                    if r["tag"] == name
                    and r["tier"] == "primary"
                    and r["ms"] == ms
                    and r["set"] == group
                )
                assert (
                    sum(r["group"] == group and r["ms"] == ms for r in checks)
                    == expected
                )
        for r in checks:
            batch, live = r["batch"], r["live"]
            assert batch["matches_saved"] and live["matches_saved"]
            assert batch["fired"] != live["fired"]
            rows.append(
                [
                    name,
                    r["ms"],
                    f"{r['group']} {r['ordinal']}",
                    r["time"],
                    r["label"],
                    f"{r['threshold']:.5f}",
                    *[f"{s['score']:.5f} ({s['winner']})" for s in (batch, live)],
                    "Batch" if batch["fired"] else "Stream",
                ]
            )
    return table(
        "Checkpoint|ms|Clip|Trigger ms|Class|Cutoff|Batch (class)|Stream (class)|Fired",
        rows,
    )


def check_limits(fresh, data):
    """Flag whether separate control recordings agree on the same settings."""
    rows = []
    for ms in BUDGETS:
        base = [
            fresh["controls"][f"{item}-{ms}-app"]["stats"]["extra"]
            for item in ("ordinary", "confusable", "long")
        ]
        old = data["controls"][str(ms)]["historical"]
        rows.append(
            [
                ms,
                REFS[ms],
                "Prior",
                old["accepted"],
                limits(old),
                fmt(base[:2]),
                base[2],
                "Limits",
            ]
        )
        for tier, title in (
            ("primary", "Main"),
            ("strict", "Stricter"),
            ("guard", "Most restrictive"),
        ):
            for r in main_rows(data, tier):
                if r["ms"] != ms or not r["within"]:
                    continue
                terms = {
                    e["set"]: e["app"]
                    for e in fresh["rows"]
                    if e["ms"] == ms
                    and e["tier"] == tier
                    and e["tag"] == r["tag"]
                    and e["selected"]
                }
                if terms:
                    assert set(terms) == set(SETS)
                    arr = [
                        terms[k]["stats"]["extra"]
                        for k in ("ordinary", "confusable", "long")
                    ]
                    clear = all(terms[k]["within"] for k in ("ordinary", "confusable"))
                    assert clear == all(
                        num <= cnt for num, cnt in zip(arr[:2], base[:2], strict=True)
                    )
                    result = [fmt(arr[:2]), arr[2], "Yes" if clear else "No"]
                else:
                    result = ["—", "—", "Untested"]
                rows.append(
                    [
                        ms,
                        tag(r),
                        title,
                        r["stats"]["accepted"],
                        limits(r["stats"]),
                        *result,
                    ]
                )
    return table(
        "ms|Detector|Setting|In time|Main alerts|New alerts|Long extra|Both new limits",
        rows,
    )


def same_file_checks(fresh, data):
    """Check every covered checkpoint, always using one sensitivity across delays."""
    controls = {
        (r["tag"], r["tier"], r["ms"], r["set"]): r["app"]
        for r in fresh["rows"]
        if r["set"] in ("ordinary", "confusable")
    }
    records = {(r["tag"], r["tier"], r["ms"]): r for r in data["rows"]}
    rows = []
    for name in sorted({k[0] for k in controls}):
        for tier in ("primary", "strict", "guard"):
            values = []
            passed = True
            for ms in BUDGETS:
                k = (name, tier, ms)
                r = records[k]
                alt = [controls[(*k, group)] for group in ("ordinary", "confusable")]
                alerts = fmt(v["stats"]["extra"] for v in alt)
                ok = r["within"] and all(v["within"] for v in alt)
                passed &= ok
                flag = "" if ok else " ↑"
                values.append(
                    f"{r['stats']['accepted']} · {limits(r['stats'])} · {alerts}{flag}"
                )
            rows.append([name, tier, *values, "yes" if passed else "no"])
    return table("File|Rule|100 ms|250 ms|500 ms|All limits", rows)


def secondary(fresh, data, profiles):
    primary = main_rows(data)
    for name, h in fresh["hashes"].items():
        assert sha(Path(name)) == h

    def entries(ms):
        yield REFS[ms], lambda s, m="app": fresh["controls"][f"{s}-{ms}-{m}"]
        for r in primary:
            if r["ms"] != ms:
                continue
            name = r["tag"]

            def find(s, m="app", name=name, ms=ms):
                return next(
                    e[m]
                    for e in fresh["rows"]
                    if e["set"] == s
                    and e["ms"] == ms
                    and e["tag"] == name
                    and e["tier"] == "primary"
                )

            yield tag(r), find

    def rows(mode):
        for ms in BUDGETS:
            for name, get in entries(ms):
                items = [get(s, mode)["stats"] for s in SETS]
                yield [
                    ms,
                    name,
                    *[items[j]["accepted"] for j in (0, 1, 2, 5)],
                    *[items[j]["extra"] for j in (3, 4, 5)],
                    f"{items[5]['extraPH']:.2f}",
                    f"{items[5]['outsideSecH']:.2f}",
                ]

    def alt():
        for ms in BUDGETS:
            for name, get in entries(ms):
                a, b, c, d = (
                    get(subset) for subset in ("held", "other", "mfa", "long")
                )
                yield [
                    ms,
                    name,
                    fmt(a["stability"]["offsets"]),
                    fmt(b["stability"]["offsets"]),
                    f"{c['stats']['accepted']} → {c['realigned']['accepted']}",
                    f"{d['stats']['accepted']} → {d['realigned']['accepted']}",
                ]

    def drift():
        for ms in BUDGETS:
            for name, get in list(entries(ms))[1:]:
                checks = [get(tag) for tag in ("held", "other")]

                def count(k, records=checks):
                    return sum(r["stream"][k] for r in records)

                yield [
                    ms,
                    name,
                    count("changedAlerts"),
                    count("changedEdits"),
                    count("changedWords"),
                    sum(x["stats"]["accepted"] for x in checks),
                    sum(x["stream"]["stats"]["accepted"] for x in checks),
                ]

    def clean():
        for ms in BUDGETS:
            for name, get in list(entries(ms))[1:]:
                o, c, l = [get(k) for k in ("ordinary", "confusable", "long")]
                yield [
                    ms,
                    name,
                    "yes" if o["within"] and c["within"] else "no",
                    interval(o["paired"]["alerts"]["extraPH"]),
                    interval(c["paired"]["alerts"]["extraPH"]),
                    interval(l["paired"]["alerts"]["extraPH"]),
                ]

    cols = "ms|Model|Known / 22|Other / 77|Interview / 41|Long / 22|Ord.|Similar|Long extra|Extra / h|Outside s/h"
    return [
        "## Checks on additional speech",
        "Each of the first four counts is timely coverage with the first sound allowed. The next three count unmatched alerts on 5.95 h of ordinary speech, 1.08 h of soundalikes and 8.92 h of continuous conversation. The final two columns give extra alerts and seconds removed outside marked words per hour on the continuous recordings. Several alerts can merge into one edit. A missing label, repeated alert or silence can look like a false positive.",
        "### Podcast edits prepared in advance",
        table(cols, rows("app")),
        "### Common 8 ms compute charge",
        table(cols, rows("common")),
        "### Did the lower alert counts repeat?",
        "Only standard 4-bit settings inside both historical limits are listed here. New alerts compare ordinary / soundalike counts on the separate 5.95 / 1.08 hours, using advance podcast edits. The last column tests them against the earlier model on those recordings. Long extra uses the 8.92 hours of conversations and has no pass threshold. In time remains the original 938-word test result. We included each checkpoint selected for a primary setting, then the additional six-layer checkpoint used for one most restrictive rule.",
        check_limits(fresh, data),
        "### One file and one alert setting on both sets",
        "Each cell gives the main timely count, main control alerts and separate control alerts, in that order. Both pairs use ordinary / similar. ↑ marks any limit exceeded on either set. Each row keeps one checkpoint and one sensitivity across delays. The cutoffs differ by delay. Guard means most restrictive. This includes discarded checkpoints for comparison. Choosing one now would need a new test.",
        same_file_checks(fresh, data),
        "### Additional control counts and uncertainty",
        "The comparison column requires both counts on the separate control speech to stay at or below the corresponding prior model. The other columns are paired 95% intervals for changes in extra alerts per hour with groups resampled. A value above zero means more alerts. Only four speaker groupings occur on the uninterrupted sample.",
        table("ms|Model|Both counts within|Ordinary|Similar|Long", clean()),
        "### Timing sensitivity",
        "Start each podcast clip with 0, 20, 40 or 60 ms of silence. Counts go in that order. Arrows compare primary and alternate alignments for interviews and conversations. Each offset is a replay of the same words. The other podcast set lacks reliable speaker grouping.",
        table("ms|Model|Known offsets|Other offsets|Interview|Long", alt()),
        "### Batched scoring versus 20 ms streaming",
        "Every student receives the same 91 nominal short podcast clips twice. Counts of changed alert sequences and edit intervals are by clip. Changed outcomes are by word out of 99. Differences can arise from the order of operations in low precision. The podcast editor is held constant.",
        table("ms|Model|Alert changes|Edit changes|Word changes|Batch|Stream", drift()),
        "### What changed at the decision boundary?",
        "For each changed alert sequence, these are the winning scores at the first disagreement. The trigger column measures time from the start of the clip. A larger score means stronger evidence. These scores are internal model values, not probabilities. The extra replay reproduced both saved alert lists. This check includes the additional checkpoint and smaller classifier file used in the speed measurements even for delays where they were not the main choice.",
        divergence(fresh, profiles),
    ]


def build(check=False):
    data, doc = consolidate(4, check)
    fp, fpdoc = consolidate(16, check)
    worker = training()
    fresh = read(VALID)
    profiles = verified()
    reference = []
    for ms in BUDGETS:
        r = data["controls"][str(ms)]
        s = r["historical"]
        reference.append(
            [
                ms,
                REFS[ms],
                f"{SIZE[ms] / 1e6:.1f}",
                s["accepted"],
                TARGETS[ms],
                s["full"],
                s["open"],
                limits(s),
                s["unmatched"],
            ]
        )
    lines = [
        "# E13 · Depth benchmark tables",
        "[Short report](DEPTH_RESULTS.md) · [Design](DEPTH_PROTOCOL.md) · [Timing](DEPTH_TIMING.md) · [Validation](DEPTH_VALIDATION.md) · [Weight precision](DEPTH_PRECISION.md) · [Primary CSV](../artifacts/detection/depth/w4/comparison.csv) · [FP16 CSV](../artifacts/detection/depth/w16/comparison.csv)",
        "## Reference and interpretation",
        "Same 10,610 clips and 938 timed words. A correct-class edit must cover everything from the end of the first phoneme until word end. Eight missing opening boundaries require the whole word. Whole means a correct-class full cover. Untouched means no part muted, including by another trigger. Extra counts unpaired triggers on positive clips.",
        "Alerts are ordinary / soundalike before merging on 10.36 / 1.88 hours. Both are separate hard limits. Match requires the earlier catch count and both limits. 95% means at least 95% of that count rounded up with both limits met. Within means both limits held but coverage was below 95%. Over means at least one limit failed. Net is the difference in timely catches.",
        table(
            "ms|Reference|MB|In time|95% floor|Whole|Untouched|Limits|Extra", reference
        ),
        "## Primary 4-bit results",
        "Layers × pass identifies a checkpoint. The pass can vary by delay based solely on the development ranking. The entries below use one file per row. Model file sizes are decimal MB and exclude software, working memory and teacher models.",
        summary(data),
        "### Gains, losses and uncertainty",
        "Each word is paired with the same word in the reference. The first interval measures the change in percentage points of timely coverage. The others measure changes in false alerts per hour. All use 5,000 paired bootstrap samples with speaker grouping. There are 34 target groups, 136 ordinary groups and 113 soundalike groups. The intervals are exploratory, with no adjustment across comparisons.",
        paired(data),
        "### Where coverage is lost",
        "No match means no corresponding correct-class alert. Late starts after the allowed opening. Short starts in time but releases before the end. Audible tail is the total audio left exposed beyond the first sound. Control cuts count seconds removed on ordinary and similar speech combined.",
        misses(data),
        "### How much audio changes?",
        "Ordinary and similar give total seconds muted on each control set. Outside counts seconds muted beyond the annotated intervals on clips containing targets. Exposed counts seconds left audible after the first sound. Control edits count the intervals left after merging adjacent mutes on ordinary / similar speech. The formal limits use the number of triggers before merging.",
        listening_costs(data),
        *missed_leader(data),
        "### Net catches by word",
        "Counts in parentheses are denominators. The two F forms share a detector class. Rare terms have little support.",
        words(data),
        "## One file for all delays",
        "Each cell shows timely catches and both control counts. ↑ marks a failed control. ★ is the single checkpoint with the highest total development utility across delays. The half files store the six-layer classifier at half precision. Unselected checkpoints and half variants are diagnostics.",
        one_file(data, doc),
        "## Alternate alert settings",
        "Each sensitivity uses a separate, predeclared development budget. No test result can change the primary choice.",
        "### Stricter",
        summary(data, "strict"),
        "### Most restrictive",
        summary(data, "guard"),
        "### Smaller classifier file on six layers",
        summary(data, "primary", True),
        *storage_delta(data, fresh),
        "## Processing-time sensitivity",
        "Archived uses the historical processing times. 16 / 8 charges 16 ms every fourth update and 8 ms elsewhere. The common comparison charges all systems 8 ms. The podcast clock assumes precomputed edits and keeps each app editor’s reserve. Archived timing determines the headline result.",
        timing(data),
        "### Warm streaming speed on this Mac",
        "The 51-second mix has three seconds of trailing silence plus rounding. Each of 2,700 measured steps includes the waveform front end, cached encoder, classifier and three gates. Playback is 20 ms divided by mean active time. Queue p95 includes previous unfinished work. Pauses and initialization are excluded from timing. Peak memory comes from MLX in each separate process, including model setup. It omits the rest of the process. Teacher is the full Tuned 20 ms model. These timings do not measure iPhone, battery or the Original text path.",
        runtime(),
        "### Speed on the previous phone study’s Mac playlist",
        "A [second timing check](DEPTH_RUNTIME.md) uses the same 91 short clips as the earlier tests. Each E13 process streams one 20 ms packet at a time through all three primary gates. Each has 25,216 updates including trailing silence. Speed divides the unpadded 431.42 seconds by active computation. Max delay includes any queue at a simulated 20 ms arrival rate with state reset between clips. Alert changes count clips with any change in class or time against the prior student streaming check at 100 / 250 / 500 ms, in that order.",
        profile_speeds(profiles),
        "### Did the observed queue change any mutes?",
        "After seeing occasional long updates, we applied the recorded packet costs to the prior streaming alerts and saved extension evidence. The measured run delivered exactly the same student alert classes and times. We simulated arrivals 20 ms apart, reset each clip, kept the 20 ms reserve and used the 10 ms edit grid. Both columns score the same 99 podcast words. The fixed column charges 8 ms. Max alert wait includes earlier pending work. Edited clips have any change in the mute intervals. This is a post hoc timing check on one Mac run, separate from the 938-word test.",
        table(
            "ms|File|Alerts|Max alert wait, ms|Over 10 ms|Edited clips|Fixed|Measured|Gained|Lost",
            sorted(latency_rows(profiles)),
        ),
        "These [archived measurements](PHONE_VALIDATION.md#which-options-run-on-the-phone) used the same 91 clips. The Swift player processes 80 ms blocks and pads the last block differently. Each earlier MLX test ran the 500 ms gate alone. The older Earlybird was profiled during a separate concurrent replay. These are end-to-end implementation comparisons through the decision, with no adjustment for changing device load.",
        reference_speeds(),
        *secondary(fresh, data, profiles),
        *precision(fp),
        "### FP16 stricter",
        summary(fp, "strict"),
        "### FP16 most restrictive",
        summary(fp, "guard"),
        "### FP16 single-checkpoint diagnostic",
        one_file(fp, fpdoc),
        "## Training and selection",
        "Each retained speech layer has 25.19 million parameters. The counts include the 1.97 million parameter classifier. The total adds the frozen audio front end and omits 10,240 normalization constants, which are stored in both files. Size includes those constants and file headers. Training minutes sum all 12 epochs and exclude setup, feature caching, export and verification. FP16 refers to encoder precision. Both standard exports use FP32 for the classifier.",
        weights(worker),
        "### Estimated sizes for a narrower model",
        "Planning estimates in decimal MB only. None of these widths was trained. For width d, one encoder block uses 24 × d² dense weights in groups of 64 (32 bytes of codes plus 4 bytes for scale and offset), plus 23 × d half-precision values. This formula matches the measured encoder bytes at width 1,024 for every depth. Keep the original 9.19 MB front end and add an FP16 projection from 1,024 to d with bias. Scale the five classifier inputs, each with 192 projection weights and two normalization values per channel. Use half precision for the classifier and approximate each header with the current file’s header size. Optimizer state, memory at runtime, and any projections used only during teaching are excluded.",
        projected_sizes(),
        "### Checkpoint choices",
        "Rows show the mean training loss and time for that epoch on one GPU. The last four columns use 764 development targets in 9,196 clips. ★ marks a depth’s primary choice at that delay. Ranking considers coverage, whole mutes, exposure and interruptions. The highest timely count alone does not choose the pass.",
        "### 4-bit deployment",
        training_rows(worker, doc, 4),
        "### FP16 control",
        training_rows(worker, fpdoc, 16),
        "## Records",
        "The two selection files contain all 72 setting choices for each precision, including alternate alert budgets. The primary study scores two extra half-classifier exports for 90 comparison rows in total. The separate FP16 study scores 72 rows.",
        f"- 4-bit selection SHA-256 `{sha(lockfile(4))}`",
        f"- FP16 selection SHA-256 `{sha(lockfile(16))}`",
        f"- Secondary replay SHA-256 `{sha(VALID)}`",
    ]
    return "\n\n".join(lines).strip() + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    content = build(args.check)
    if args.check:
        assert content == DOC.read_text()
    else:
        DOC.write_text(content)
    print(DOC, len(content), "characters")
