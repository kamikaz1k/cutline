"""Audit 100 ms offsets without treating repetitions as independent test examples."""

from pathlib import Path

from .artifacts import LOCK
from .bird_offsets import PHASES
from .bird_pairs import PAIRS
from .bird_serial import SERIAL, input_id
from .paths import digest, read
from .robustness import EXTRA, TIERS
from .shifted import REPORT


def verified_pairs():
    r = read(PAIRS)
    assert read(SERIAL)["source"] == input_id()
    assert r["lock"] == digest(LOCK) and r["serial"] == digest(SERIAL)
    assert r["code"] == digest(Path(__file__).with_name("bird_pairs.py"))
    assert r["rapid"] == digest(REPORT) and r["budgets"] == digest(EXTRA)
    assert r["phases"] == list(PHASES)
    for grid, rows in r["results"].items():
        a = rows["adaptive"]
        assert a["alerts"][0]["accepted"] == {"10": 102, "20": 94}[grid]
        assert a["alerts"][0]["ordinary"] == 26 and a["alerts"][0]["confusable"] == 9
        for k in TIERS:
            d = rows[k]
            v = d["versus"]
            assert v["stable"]["added"] - v["stable"]["lost"] == d["all"] - a["all"]
            for u, w, t in zip(a["alerts"], d["alerts"], v["change"], strict=True):
                assert t["netPass"] == w["accepted"] - u["accepted"]
                assert t["within"] == all(w[q] <= u[q] for q in ("ordinary", "confusable"))
    return r["results"]


def dashboard_values():
    data = verified_pairs()
    result = {"bird_paired": 1}
    for grid, group in data.items():
        for kind in ("adaptive", "primary"):
            name = f"bird_{grid}_{kind}_"
            result[name + "all"] = group[kind]["all"]
            for p, r in zip(PHASES, group[kind]["alerts"], strict=True):
                for k in ("accepted", "ordinary", "confusable"):
                    result[f"{name}{p}_{k}"] = r[k]
    return result


def table_text():
    from .report import brief, interval, table

    serial = read(SERIAL)
    z = serial["zero"]
    rows = []
    diffs = []
    same = []
    changed = []
    for g, group in verified_pairs().items():
        for k, label in (
            ("adaptive", "Earlybird"),
            ("batch", "Earlybird batch only"),
            ("primary", "20 ms primary"),
            ("strict", "20 ms strict"),
            ("matched", "20 ms less restrictive"),
        ):
            row = group[k]
            rows.append(
                [g, label, *map(brief, row["alerts"]), row["all"], row["some"], row["none"]]
            )
            if k in TIERS:
                item = row["versus"]
                h = item["stable"]
                same.append(
                    [
                        g,
                        label,
                        h["both"],
                        h["added"],
                        h["lost"],
                        h["neverToAlways"],
                        h["alwaysToNever"],
                        item["within"],
                        item["withinThree"],
                    ]
                )
                if k == "primary":
                    for p, c in zip(PHASES, item["change"], strict=True):
                        ci = c["intervals"]["targets"]["passPP"]
                        diffs.append(
                            [
                                g,
                                p,
                                f"+{c['addedPass']} / −{c['lostPass']}",
                                f"{c['netPass']:+}",
                                interval(ci),
                                f"{c['ordinary']:+} / {c['confusable']:+}",
                                f"{c['unmatched']:+}",
                                "yes" if c["within"] else "no",
                            ]
                        )
        for k in ("adaptive", "primary"):
            q = group[k]["affected"]
            changed.append(
                [g, k, *[f"{q[s]['all']} / {q[s]['any']}" for s in ("ordinary", "confusable")]]
            )
    probes = sum(v["selected"] for v in serial["results"].values())
    maxerr = max(v["peak"] for v in serial["results"].values())
    return [
        "## Earlybird on the same shifted clips",
        "[Additional 100 ms check](CADENCE20_EARLYBIRD_CHECK.md). This comparison was proposed after the primary offset study. The original primary results and choices remain fixed. Service traces remain tied to each detector’s clock. Each cell gives timely mutes · ordinary / soundalike alerts. The first two rows per grid distinguish the reference using serial checks from a batch-only estimate.",
        table("Edit ms|System|Original|+20 ms|+40 ms|+60 ms|All|Some|None", rows),
        "Primary 20 ms detector versus adaptive Earlybird at the same offset and edit precision. The paired interval is for change in coverage in percentage points, resampling linked groups. Alerts gives the changes on ordinary speech and soundalikes. Extra counts unmatched alerts on target clips. Both compares the two control counts on the corresponding shifted recordings.",
        table("Grid|Offset|Gains / losses|Net|95% change, pp|Alerts|Extra|Both", diffs),
        "The next table counts words passing in every alignment. Both counts shared stable words. New counts stable words only for the new detector and Lost counts the reverse. New and Lost include words sometimes protected by the other detector. The next two columns restrict this to never versus always. The last columns count offsets meeting both matched control limits and adding the third limit for extra alerts in positives.",
        table("Grid|System|Both|New|Lost|Never to all|All to never|Within / 4|Three / 4", same),
        "The same alert count may involve different clips. Each cell gives clean clips triggering at all four offsets / at least once. Starting an edit on a finer grid cannot change which alerts are issued.",
        table("Grid|System|Ordinary|Soundalikes", changed),
        f"At the original alignment, {z['changed']} of 10,610 clips had different alert sequences in batched Earlybird versus the historical stream. Over {z['count']:,} updates the mean absolute difference in the winning score was {z['mean']:.4f} and the maximum was {z['max']:.4f}. The original reference uses all stored serial scores. Eight replayed serial traces matched bit for bit.",
        f"On the three new alignments, {probes:,} clip views with a peak within one score unit below the threshold or higher were rerun in the serial implementation. This checked {serial['ticks']:,} updates. The largest observed score change on them was {maxerr:.4f}. No labels were used to choose them. All other views were quiet with at least a one-unit margin in the batch result. This empirical guard cannot prove that a serial replay of every quiet view would add no alerts.",
    ]
