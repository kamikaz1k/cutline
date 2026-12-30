"""Compose the validation tables from paired aggregates and locked historical scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts import listening_burden, listening_groups, phone_tradeoffs, student_results

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/detection/student"
DOC = ROOT / "docs/PHONE_VALIDATION.md"
START = "<!-- phone evidence begin -->"
END = "<!-- phone evidence end -->"
METHODS = ("staged", "rapid", "direct", "student")
NAMES = {
    "staged": "Original",
    "rapid": "Tuned",
    "direct": "Earlybird",
    "student": "E02 finalist",
}
DELAYS = (100, 250, 500)
ORDER = (
    "old",
    "held",
    "other",
    "long",
    "mfa",
    "carryheld",
    "carryother",
    "ordinary",
    "confusable",
)
SETS = {
    "old": "Earlier 938",
    "held": "22 independent",
    "other": "77 exploratory",
    "long": "Conversations",
    "mfa": "Interviews",
    "carryheld": "22 in context",
    "carryother": "77 in context",
    "ordinary": "Ordinary",
    "confusable": "Soundalikes",
}


def read(path):
    return json.loads(path.read_text())


def table(cols, rows, left=1):
    return "\n".join(
        "| " + " | ".join(str(c) for c in row) + " |"
        for row in [cols, ["---"] * left + ["---:"] * (len(cols) - left), *rows]
    )


def cell(data, tag, ms, mode="app"):
    return data["cells"].get(f"{tag}-{ms}-{mode}", {})


def both(row):
    return bool(row.get("staged") and row.get("rapid"))


def pair(row, k="accepted"):
    return " / ".join(str(row[m]["stats"][k]) for m in METHODS[:2])


def interval(q):
    if "interval" not in q:
        return "—"
    return " to ".join(f"{i:+.2f}" for i in q["interval"])


def clock_table(data):
    guide = read(ROOT / "podcasts/App/Resources/DetectorGuide.json")
    assert guide["n"] == 938
    rows = []
    for record in guide["rows"]:
        ms = record["ms"]
        app, common, slow = [
            cell(data, "old", ms, k) for k in ("app", "common", "slow")
        ]
        prior = f"{record['staged']['hits']} / {record['tuned']['hits']}"
        rows.append(
            [f"{ms} ms", prior, pair(common), pair(slow), pair(app), pair(app, "open")]
        )
    return table(
        [
            "Delay",
            "Prior costs",
            "Equal 8 ms",
            "Equal 16 ms",
            "App rules",
            "App untouched",
        ],
        rows,
    )


def baseline_table(data):
    rows = []
    for ms in DELAYS:
        for method in METHODS:
            row = cell(data, "old", ms).get(method)
            if not row:
                continue
            s = row["stats"]
            rows.append(
                [
                    f"{ms} ms",
                    NAMES[method],
                    s["accepted"],
                    s["full"],
                    s["open"],
                    f"{s['pastMS'] / 1000:.1f}",
                    f"{s['outsideMS'] / 1000:.1f}",
                    f"{row['raw']['ordinary']} / {row['raw']['confusable']}",
                    "Yes" if row["within"] else "No",
                ]
            )
    return table(
        [
            "Delay",
            "Detector",
            "Timely",
            "Whole",
            "Untouched",
            "Leaked s",
            "Outside s",
            "Raw alerts",
            "Within limits",
        ],
        rows,
        2,
    )


def concentration(data):
    """Count each marked word once, then show two sensitivity checks."""
    rows = []
    anchor = listening_groups.comparison(BASE, data, 500, "staged", "rapid")
    for ms in (500, 250, 100):
        for left, right in (
            ("staged", "rapid"),
            ("staged", "direct"),
            ("staged", "student"),
            ("rapid", "student"),
        ):
            if right == "student" and ms != 500 and left == "staged":
                continue
            if right not in cell(data, "old", ms):
                continue
            s = listening_groups.comparison(BASE, data, ms, left, right)
            for k in ("groups", "n", "small"):
                assert s[k] == anchor[k]
            assert s["large"][0] == anchor["large"][0]
            rows.append(
                [
                    ms,
                    NAMES[left] + " / " + NAMES[right],
                    f"{s['wins']} / {s['losses']} / {s['tied']}",
                    f"{s['large'][1]} / {s['large'][2]}",
                    f"{s['rest'][1]} / {s['rest'][2]}",
                    f"{s['weighted']:+.2f}",
                    f"{s['equal']:+.2f}",
                    " to ".join(f"{n:+.2f}" for n in s["leave_one"]),
                ]
            )
    big, a, b = anchor["large"]
    rest, u, v = anchor["rest"]
    return "\n\n".join(
        [
            "### How much does the speaker mix matter?",
            (
                f"At 500 ms, three groups supplied {big} of {anchor['n']} benchmark words and {a - b} of Original’s "
                f"{a - b + u - v} extra timely catches over Tuned. Across all other groups Original still led {u} to {v}. "
                "The lead nearly disappears when every group has equal weight. "
                f"That gives the same influence to a single example as to hundreds. {anchor['small']} of "
                f"{anchor['groups']} groups supplied fewer than five words."
            ),
            (
                "The first three count columns show which detector caught more within each group, then the on-time word totals in the three largest groups and the rest. "
                "The last three columns subtract the second model’s coverage from the first in percentage points, counting every word equally, counting each group equally, or dropping one group at a time and counting the remaining words equally. "
                "These are sensitivity checks using app timing. They do not change the selection criteria."
            ),
            table(
                [
                    "ms",
                    "First / second",
                    "Groups first / second / tied",
                    f"Largest {big}",
                    f"Other {rest}",
                    "By word",
                    "By group",
                    "Drop one group",
                ],
                rows,
                2,
            ),
        ]
    )


def independent_table(data):
    rows = []
    for tag in ("held", "other", "mfa", "long"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            if not both(app):
                continue
            common = cell(data, tag, ms, "common")
            values = data["paired"][f"{tag}-{ms}-app"]["staged-rapid"]
            rows.append(
                [
                    SETS[tag],
                    ms,
                    pair(app),
                    pair(common),
                    pair(app, "open"),
                    f"{values['gains']} / {values['losses']}",
                    f"{values['onTimePP']['delta']:+.1f}",
                    interval(values["onTimePP"]),
                ]
            )
    return table(
        [
            "Speech",
            "ms",
            "Timely, app",
            "Equal 8 ms",
            "Untouched, app",
            "Only original / only tuned",
            "Δ pp",
            "Paired 95% interval",
        ],
        rows,
    )


def compact_comparison(data):
    coverage, controls = [], []
    for tag in ("old", "held", "other", "mfa", "long", "ordinary", "confusable"):
        for ms in DELAYS:
            base = "staged" if ms == 500 else "rapid"
            current = cell(data, tag, ms)
            for small in ("direct", "student"):
                if base not in current or small not in current:
                    continue
                q = data["paired"][f"{tag}-{ms}-app"][f"{base}-{small}"]
                a, b = current[base]["stats"], current[small]["stats"]
                key = [SETS[tag], ms, NAMES[small]]
                if tag in ("ordinary", "confusable"):
                    controls.append(
                        key
                        + [
                            f"{a['extra']} / {b['extra']}",
                            f"{q['extraPH']['delta']:+.2f}",
                            interval(q["extraPH"]),
                            f"{q['outsideSecH']['delta']:+.2f}",
                        ]
                    )
                else:
                    assert a["accepted"] - b["accepted"] == q["gains"] - q["losses"]
                    coverage.append(
                        key
                        + [
                            f"{a['accepted']} / {b['accepted']}",
                            f"{q['gains']} / {q['losses']}",
                            f"{a['open']} / {b['open']}",
                            f"{q['onTimePP']['delta']:+.1f}",
                            interval(q["onTimePP"]),
                        ]
                    )
    parts = []
    if coverage:
        parts.extend(
            [
                "### Does the compact model catch the same words?",
                "App timing. Each pair shows **phone reference / smaller model**. The reference is original Nemotron at 500 ms and Tuned at the shorter delays. The exclusive catches identify different errors even if totals are similar. A positive difference means the reference caught more, in percentage points.",
                table(
                    [
                        "Speech",
                        "ms",
                        "Compact",
                        "On time",
                        "Only one",
                        "Untouched",
                        "Δ pp",
                        "Paired 95% interval",
                    ],
                    coverage,
                ),
            ]
        )
    if controls:
        parts.extend(
            [
                "For the new clean recordings, positive differences mean the phone reference interrupted more often or removed more seconds per hour. Keep ordinary speech and soundalikes separate.",
                table(
                    [
                        "Speech",
                        "ms",
                        "Compact",
                        "Alerts",
                        "Δ alerts/h",
                        "Paired 95% interval",
                        "Δ muted s/h",
                    ],
                    controls,
                ),
            ]
        )
    return "\n\n".join(parts)


def cutoff_table(data):
    if not data.get("cutoff"):
        return ""
    names = {"original": "Existing", "primary": "Raised", "strict": "Strict"}
    rows = []
    for ms in DELAYS:
        for key, name in names.items():
            r = data["cutoff"][str(ms)][key]
            s = r["stats"]
            rows.append(
                [
                    ms,
                    name,
                    " / ".join(map(str, r["dev"])),
                    s["accepted"],
                    s["full"],
                    s["open"],
                    f"{s['ordinary']} / {s['confusable']}",
                    s["unmatched"],
                    f"{r['gained']} / {r['lost']}",
                    r["minimum"],
                    "Yes" if r["within"] else "No",
                ]
            )
    return "\n\n".join(
        [
            "### Can the existing Earlybird meet the limits with a stricter cutoff?",
            "This [secondary diagnostic](COMPACT_CUTOFF_PROTOCOL.md) holds the 24.3 MB classifier fixed and uses the historical research clock on all 938 words. Only the threshold changes. Both new cutoffs were set on development controls. Pairs in the alert columns show ordinary / soundalike counts. Gains and losses are relative to the existing cutoff. The last column checks both alert ceilings. The coverage minimum is separate.",
            table(
                [
                    "ms",
                    "Cutoff",
                    "Dev alerts",
                    "On time",
                    "Whole",
                    "Untouched",
                    "Test alerts",
                    "Extras",
                    "Gained / lost",
                    "Minimum",
                    "Alerts pass",
                ],
                rows,
                2,
            ),
        ]
    )


def timing_table(data):
    rows = []
    for tag in ("held", "other"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            if not both(app):
                continue
            for model in METHODS:
                if model not in app:
                    continue
                rec = app[model]
                s = rec["stats"]
                st = rec["stability"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[model],
                        " / ".join(map(str, st["offsets"])),
                        st["always"],
                        " / ".join(map(str, rec["offsets"])),
                        f"{s['agreed_hits']} / {s['agreed']}",
                    ]
                )
    return table(
        [
            "Speech",
            "ms",
            "Detector",
            "0 / 20 / 40 / 60 ms",
            "Always",
            "Extra alerts by offset",
            "ASR subset",
        ],
        rows,
        1,
    )


def all_measures(data):
    rows = []
    for tag in ("held", "other", "mfa", "long"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            for model in METHODS:
                if model not in app:
                    continue
                rec = app[model]
                s = rec["stats"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[model],
                        f"{s['accepted']} / {s['n']}",
                        s["full"],
                        s["open"],
                        s["extra"],
                        f"{s['pastMS'] / 1000:.2f}",
                        f"{s['outsideMS'] / 1000:.2f}",
                        rec.get("realigned", {}).get("accepted", "—"),
                    ]
                )
    return table(
        [
            "Speech",
            "ms",
            "Detector",
            "Timely",
            "Whole",
            "Untouched",
            "Extra",
            "Leaked s",
            "Outside s",
            "Other timing",
        ],
        rows,
    )


def clean_table(data):
    rows = []
    for tag in ("ordinary", "confusable"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            paired = data["paired"].get(f"{tag}-{ms}-app", {}).get("staged-rapid", {})
            for model in METHODS:
                if model not in app:
                    continue
                r = app[model]["stats"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[model],
                        f"{r['hours']:.3f}",
                        app[model]["allTriggers"],
                        r["extra"],
                        r["agreedExtra"],
                        f"{r['extraPH']:.2f}",
                        r["edits"],
                        f"{r['outsideSecH']:.2f}",
                        interval(paired["extraPH"])
                        if paired and model == "staged"
                        else "—",
                    ]
                )
    return table(
        [
            "Speech",
            "ms",
            "Detector",
            "Hours",
            "Raw",
            "Audible alerts",
            "Agreed subset",
            "Alerts/h",
            "Cuts",
            "Outside s/h",
            "Original − tuned 95% / h",
        ],
        rows,
    )


def prefix_table(data):
    rows = []
    for tag in ("old", "held", "other", "mfa", "long"):
        for ms in DELAYS:
            cells = cell(data, tag, ms)
            if not both(cells):
                continue
            for model in METHODS:
                if model not in cells:
                    continue
                c = cells[model]["prefix"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[model],
                        c["whole"],
                        c["cap60"],
                        c["cap100"],
                        c["primary"],
                        c["halfway"],
                    ]
                )
    return table(
        [
            "Speech",
            "ms",
            "Detector",
            "Whole",
            "≤60 ms",
            "≤100 ms",
            "First sound",
            "At least halfway",
        ],
        rows,
    )


def after_mute(data):
    """A secondary transcription control. Never used to pick a model or threshold."""
    rows = []
    reference = []
    for tag, size in (("held", 22), ("other", 77)):
        raw = BASE / "fresh" / f"audibility-{tag}.json"
        bounds = BASE / "fresh" / f"bounds-{tag}.json"
        if not raw.exists() or not bounds.exists():
            continue
        original, check = read(raw), read(bounds)
        assert original["source"] == check["pin"]
        program = ROOT / "detection/student/audibility.py"
        assert (
            original["source"]["program"]
            == hashlib.sha256(program.read_bytes()).hexdigest()
        )
        assert original["source"]["model"] == "parakeet-tdt-0.6b-v2"
        a, b = original["results"], check["results"]
        assert all(a[k] == b[k] for k in ("reference", "uncut"))
        heard = a["uncut"]["heard"]
        for record in [*a.values(), *b.values()]:
            assert record["targets"] == size and record["heard"] == heard
            assert 0 <= record["remaining"] <= heard <= size
        assert sum(check["byClass"].values()) == a["reference"]["remaining"]
        reference.append(
            [
                SETS[tag],
                f"{heard} / {size}",
                *[
                    b[name]["remaining"]
                    for name in ("reference", "120-0", "0-120", "120-120", "240-240")
                ],
            ]
        )
        for ms in DELAYS:
            app = cell(data, tag, ms)
            for method in METHODS:
                key = f"{method}-{ms}"
                if key not in a:
                    continue
                assert method in app and app[method]["stats"]["n"] == size
                x = a[key]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[method],
                        f"{x['remaining']} / {heard}",
                        x["wholeRestored"],
                        x["introduced"],
                    ]
                )
    if not rows:
        return ""
    return "\n\n".join(
        [
            "### Does another recognizer still transcribe the word?",
            "Parakeet transcribed each uncut clip and the same audio silenced at the saved app boundaries. Count only target classes it recognized before the cut, up to the marked count in that clip. Lower is better. Classes can repeat, so these are counts per clip without a word-to-word alignment. The last column counts extra class predictions absent from the uncut output, including repeated predictions.",
            table(
                [
                    "Speech",
                    "ms",
                    "Detector",
                    "Still transcribed / before",
                    "Also after reference mute",
                    "New predictions",
                ],
                rows,
            ),
            "As a check, silence every marked word exactly, then add the indicated padding in milliseconds. Some words can still be predicted from context or audio outside an imprecise label. These predictions cannot establish what a human listener heard. Padding is a diagnostic only, with no effect on the cuts or scores above.",
            table(
                [
                    "Speech",
                    "Before / marked",
                    "Exact mute",
                    "120 earlier",
                    "120 later",
                    "120 both",
                    "240 both",
                ],
                reference,
            ),
        ]
    )


def carry_table(data):
    rows = []
    for tag in ("carryheld", "carryother"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            for model in METHODS:
                if model not in app:
                    continue
                rec = app[model]
                s = rec["stats"]
                z = rec["change"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[model],
                        z["isolated"],
                        s["accepted"],
                        z["gains"],
                        z["losses"],
                        s["open"],
                        f"{z['audibleChange']:+d}",
                    ]
                )
    return table(
        [
            "Speech",
            "ms",
            "Detector",
            "Isolated",
            "In context",
            "Gained",
            "Lost",
            "Untouched",
            "Δ open",
        ],
        rows,
    )


def history_table(data):
    rows = []
    for tag in ("held", "other"):
        methods = data.get("history", {}).get(tag, {})
        for ms in DELAYS:
            for name in METHODS:
                q = methods.get(name, {}).get(str(ms))
                if not q:
                    continue
                assert q["n"] == cell(data, tag, ms)[name]["stats"]["n"]
                rows.append(
                    [
                        SETS[tag],
                        ms,
                        NAMES[name],
                        q["reset"],
                        q["history"],
                        q["gains"],
                        q["losses"],
                        interval(q["onTimePP"]),
                    ]
                )
    if not rows:
        return ""
    return "\n\n".join(
        [
            "### Can preceding speech alone explain a change?",
            "In this supplementary check each detector either resets before a target excerpt or carries state from the earlier excerpts. Verify identical samples and identical input timing. In both paths keep only alerts and extension decisions through the last complete 80 ms packet inside the clip. Reapply the same app edits and target matching on that window. This removes evidence from the next excerpt and from artificial trailing silence. Some near-end words become harder in both paths. Compare only within each row. The interval is for the change in percentage points with earlier speech.",
            table(
                [
                    "Speech",
                    "ms",
                    "Detector",
                    "Reset",
                    "Kept history",
                    "Gained",
                    "Lost",
                    "Paired 95% interval",
                ],
                rows,
            ),
            "Carried state includes detector history, the refractory interval after an alert and potentially the transcript decoder. The comparison cannot distinguish language context from an acoustic cache, a different amount of warm-up or a gate already in progress.",
        ]
    )


def transfer(data):
    rows = []
    for tag in ("held", "other", "long", "carryheld", "carryother"):
        for ms in DELAYS:
            app = cell(data, tag, ms)
            if not {"staged", "acoustic"} <= set(app):
                continue
            a, b = (app[m]["stats"] for m in ("acoustic", "staged"))
            rows.append(
                [
                    SETS[tag],
                    ms,
                    f"{a['accepted']} → {b['accepted']}",
                    f"{a['open']} → {b['open']}",
                    f"{a['extra']} → {b['extra']}",
                    f"{(b['outsideMS'] - a['outsideMS']) / 1000:+.1f}",
                ]
            )
    return table(
        ["Speech", "ms", "Timely", "Untouched", "Extra alerts", "Δ outside s"], rows
    )


def partners(data):
    rows = data.get("conversationPairs", [])
    if not rows or "student" not in rows[0]:
        return ""
    comparison = data["paired"]["long-500-app"]["rapid-student"]
    alerts = comparison["extraPH"]
    counts = data["cells"]["long-500-app"]
    methods = ("staged", "rapid", "direct", "student")
    pairs = [
        [f"{r['samples'] / 57_600_000:.2f}", r["n"]]
        + [f"{r[m]['accepted']} / {r[m]['extra']}" for m in methods]
        for r in rows
    ]
    a, b = (counts[k]["stats"] for k in ("rapid", "student"))
    delta = [a[k] - b[k] for k in ("accepted", "extra")]
    decisive = [
        r
        for r in rows
        if [r["rapid"][k] - r["student"][k] for k in ("accepted", "extra")] == delta
    ]
    note = ""
    if len(decisive) == 1 and all(delta):
        note = (
            f" Excluding the {decisive[0]['samples'] / 57_600_000:.2f}-hour pair leaves Tuned "
            "and E02 tied on both counts."
        )
    return "\n\n".join(
        [
            "### Does the smaller detector interrupt less than Tuned?",
            (
                "At 500 ms, the 16 conversations come from just four speaker pairs. Each row collects all "
                "of one pair’s recordings. The numbers show **words muted in time / extra alerts**. "
                "A lower second number means fewer unmatched alerts."
            ),
            table(["Hours", "Marked", *[NAMES[m] for m in methods]], pairs, 0),
            (
                f"Tuned minus E02 was {alerts['delta']:+.2f} extra alerts per hour "
                f"(paired 95% interval {interval(alerts)}).{note} "
                "This sample cannot reliably distinguish their interruption rates. "
                "See [the speaker mix](#how-much-does-the-speaker-mix-matter) for the comparison on the larger benchmark."
            ),
        ]
    )


def conversations(data):
    path = BASE / "fresh/alert-ambiguity.json"
    if not path.exists():
        return ""
    receipts = read(path)
    rows = []
    for ms in DELAYS:
        for model in METHODS:
            rec = receipts.get(f"{model}-{ms}")
            if not rec:
                continue
            s = cell(data, "long", ms)[model]["stats"]
            assert rec["n"] == s["extra"]
            rows.append(
                [
                    ms,
                    NAMES[model],
                    s["extra"],
                    f"{s['extraPH']:.2f}",
                    rec["noMatch"],
                    rec["noInterruptions"],
                    rec["maximum"],
                    f"{s['outsideSecH']:.2f}",
                ]
            )
    breakdown = table(
        [
            "ms",
            "Detector",
            "Extra",
            "Extra/h",
            "Neither transcript",
            "No extras / 16",
            "Max in one",
            "Outside s/h",
        ],
        rows,
    )
    pairs = []
    for ms in DELAYS:
        value = data["paired"].get(f"long-{ms}-app", {})
        for model in METHODS[1:]:
            rec = value.get(f"staged-{model}")
            if not rec or "extraPH" not in rec:
                continue
            rate = rec["extraPH"]
            assert rate["contributing"] == 4
            loo = " to ".join(f"{v:+.2f}" for v in rate["leaveOneOut"])
            pairs.append(
                [
                    ms,
                    NAMES[model],
                    f"{rate['delta']:+.2f}",
                    interval(rate),
                    loo,
                    f"{rec['outsideSecH']['delta']:+.2f}",
                ]
            )
    if not pairs:
        return breakdown
    return "\n\n".join(
        [
            breakdown,
            "Subtract the other detector’s rate from original Nemotron’s. Positive means more interruptions or more surrounding audio lost with original. Each of the four speaker pairs stays together, including conversations with zero targets. The leave-one-out range drops one pair at a time. These small-sample intervals describe this material only.",
            table(
                [
                    "ms",
                    "Compared with",
                    "Δ extras/h",
                    "Paired 95% interval",
                    "Leave one pair out",
                    "Δ outside s/h",
                ],
                pairs,
                2,
            ),
        ]
    )


def speed_table(data):
    rows = []
    for tags, label in (
        (("held", "other"), "91 target clips"),
        (("mfa",), "Interviews"),
        (("ordinary",), "Ordinary"),
        (("confusable",), "Soundalikes"),
        (("long",), "Conversations"),
        (("carryheld", "carryother"), "Joined excerpts"),
    ):
        if not all(both(cell(data, tag, 500)) for tag in tags):
            continue
        for method in ("staged", "rapid"):
            stats = [cell(data, tag, 500)[method]["stats"] for tag in tags]
            seconds, active, packets, late = [
                sum(s[k] for s in stats)
                for k in ("hours", "seconds", "packets", "late")
            ]
            seconds *= 3600
            assert active > 0 and packets >= late >= 0
            rows.append(
                [
                    label,
                    NAMES[method],
                    f"{seconds:.1f}",
                    f"{seconds / active:.1f}×",
                    f"{active * 1000 / packets:.2f}",
                    f"{late} / {packets}",
                ]
            )
    return table(
        ["Speech", "Detector", "Audio s", "Speed", "Mean ms / packet", "Over 80 ms"],
        rows,
        2,
    )


def serial_table():
    rows = []
    for p in sorted((BASE / "fresh").glob("serial-*.json")):
        rec = read(p)
        m = rec["timing"]
        checks = [rec[t]["alerts"] for t in ("held", "other") if t in rec]
        totals = [
            sum(c[k] for c in checks)
            for k in ("same", "serial", "batch", "appEditDiff")
        ]
        rows.append(
            [
                rec["name"],
                rec["ms"],
                rec["hop"],
                m["packets"],
                f"{1000 * m['seconds'] / m['packets']:.2f}",
                f"{m['p50']:.2f}",
                f"{m['p95']:.2f}",
                f"{m['p99']:.2f}",
                m["over"],
                f"{m['speed']:.1f}×",
                " / ".join(map(str, totals[:3])),
                totals[3],
            ]
        )
    return table(
        [
            "Model",
            "Preview ms",
            "Hop ms",
            "Packets",
            "Mean ms",
            "p50 ms",
            "p95 ms",
            "p99 ms",
            "Over hop",
            "Speed",
            "Same / serial / batch",
            "Clip edits differ",
        ],
        rows,
    )


def machine_table(data):
    runtime = student_results.runtime(BASE, data)
    rows = []
    for k, label in (
        ("staged", "Original Nemotron"),
        ("rapid", "Tuned 20 ms"),
        ("direct", "Earlybird"),
        ("student500", "Earlybird E02"),
    ):
        if k not in runtime:
            continue
        info = runtime[k]
        rows.append(
            [
                label,
                f"{info['size'] / 1e6:,.1f} MB",
                f"{info['mac']:.1f}×",
                f"{info['phone']:.1f}×" if "phone" in info else "—",
            ]
        )
    return table(["500 ms preview", "Weights", "Mac", "iPhone 17 Pro"], rows)


def failure_review(summary):
    """Keep the diagnostic on the research clock. This never selects a rule."""
    path = BASE / "results/miss-audit.json"
    if not path.exists():
        return ""
    audit = read(path)
    assert audit["source"] == student_results.sha(path.parent / "summary.json")
    assert audit["program"] == student_results.sha(ROOT / "scripts/student_misses.py")
    rows = []
    for ms in reversed(DELAYS):
        (frozen,) = (r for r in summary["results"] if r["focus"] and r["ms"] == ms)
        original = frozen["stats"]
        result = audit[str(ms)]
        s = result["counts"]
        lost = result["missedLeader"]
        assert original["accepted"] == s["timely"]
        assert original["misses"] == s["below"]
        assert original["matched"] == s["timely"] + s["late"] + s["short"]
        assert sum(lost.values()) == frozen["change"]["lostPass"]
        rows.append(
            [
                ms,
                s["below"],
                original["matched"],
                sum(lost.values()),
                lost["below"],
                lost.get("late", 0),
                lost.get("short", 0),
            ]
        )
    direct, second = (audit["500"]["teacherRoutes"][k] for k in ("direct", "recheck"))
    assert sum(direct.values()) + sum(second.values()) == 741
    assert sum(direct.values()) - direct["timely"] == 147
    assert sum(second.values()) - second["timely"] == 8
    return "\n\n".join(
        [
            "### Would more time to edit close the gap?",
            (
                "For every unmatched target, the correct class score stayed below the frozen cutoff from the labeled start through one second after the end, "
                "or until the clip ran out. The check replays the saved scores without changing a threshold. No unmatched case here is explained by a second class winning, another word claiming an alert or the 720 ms cooldown."
            ),
            table(
                [
                    "ms",
                    "Below cutoff",
                    "All matches",
                    "Only leader on time",
                    "Of those below cutoff",
                    "Late",
                    "Short",
                ],
                rows,
            ),
            (
                "**At 500 ms the existing matches can cover at most 664 words**, even if all 13 late starts and three short cuts become perfect. "
                "That would still leave 40 to reach 704. This is a bound for these alerts and labels. It gives full credit even to a decision that was too late to use in the player."
            ),
            (
                "Of Original’s 741 timely catches, 726 came directly from sound and 15 needed its acoustic recheck. Earlybird E02 kept 579 and seven respectively. "
                "That leaves 147 direct and eight rechecked catches that only the larger model made. "
                "The [spelling fallback](../podcasts/Tuned.md#which-check-triggered-each-timely-edit) contributed no extra timely catch on this clock. "
                "Its absence in the student cannot account for these losses. This comparison cannot isolate the effect of model size, targets or calibration."
            ),
        ]
    )


def student_table():
    path = BASE / "results/summary.json"
    if not path.is_file():
        return ""
    limits = read(BASE / "phone.json")["limits"]
    study = student_results.verified(BASE, limits)
    summary = read(path)
    pairs_path = BASE / "results/teacher_comparisons.json"
    names = {
        "labels": "Labels only",
        "original": "Original",
        "rapid": "Tuned",
        "both": "Both",
        "features": "Both + features",
    }
    overview, errors, probes, primary, strict, contrasts = [], [], [], [], [], []

    def pretty(row):
        return f"{row['accepted']} · {row['ordinary']} / {row['confusable']}"

    def verdict(row):
        if not row["within"]:
            return "Over limit"
        return "Meets goal" if row["retained"] else "Below 95%"

    for ms in reversed(DELAYS):
        key = str(ms)
        (chosen,) = [
            row for row in summary["results"] if row["focus"] and row["ms"] == ms
        ]
        selected = chosen["tag"].split("-")[0]
        stats = chosen["stats"]
        base, clean, similar = limits[key]
        target = (base * 95 + 99) // 100
        main = study[key]["primary"][selected]
        assert main["chosen"] and stats["accepted"] == main["accepted"]
        overview.append(
            [
                ms,
                names[selected] + " · " + str(main["epoch"]),
                f"{stats['accepted']} / {target}",
                f"{stats['ordinary']} / {clean}",
                f"{stats['confusable']} / {similar}",
                verdict(main),
            ]
        )
        errors.append(
            [
                ms,
                stats["misses"],
                stats["matchedLate"],
                stats["matchedShort"],
                stats["open"],
                stats["unmatched"],
                f"{stats['pastMS'] / 1000:.2f}",
            ]
        )
        changes = chosen["change"]
        lo, hi = chosen["intervals"]["targets"]["passPP"]
        assert changes["addedPass"] - changes["lostPass"] == stats["accepted"] - base
        probes.append(
            [
                ms,
                base,
                stats["accepted"],
                changes["addedPass"],
                changes["lostPass"],
                f"{stats['accepted'] - base:+d}",
                f"{lo:+.1f} to {hi:+.1f}",
                " / ".join(
                    str(chosen["sensitivity"][str(cost)]["accepted"])
                    for cost in (12, 20)
                ),
            ]
        )
        for arm in student_results.ARMS:
            row = study[key]["primary"][arm]
            other = study[key]["strict"][arm]
            primary.append(
                [
                    ms,
                    names[arm] + (" *" if arm == selected else ""),
                    row["epoch"],
                    row["accepted"],
                    row["open"],
                    row["ordinary"],
                    row["confusable"],
                    verdict(row),
                ]
            )
            strict.append(
                [
                    ms,
                    names[arm],
                    f"{row['epoch']} → {other['epoch']}",
                    pretty(row),
                    pretty(other),
                    verdict(other),
                ]
            )
    parts = [
        (
            "These tables use the [predeclared compact target](EARLYBIRD_DISTILL_PROTOCOL.md). "
            "The compact detector pays 8 ms for every 20 ms update. The earlier leaders keep their historical costs. "
            "Count the first sound as permitted and use the 10 ms edit grid. A finalist needs at least 95% of the leader’s timely catches and must meet both alert limits. "
            "The player comparison above gives the detector time to scan ahead."
        ),
        table(
            [
                "ms",
                "Development pick · epoch",
                "Timely / minimum",
                "Ordinary / max",
                "Similar / max",
                "Result",
            ],
            overview,
            2,
        ),
        "### Comparing the chosen compact models with the previous leaders",
        (
            "At 500 ms the reference is Original. At 250 and 100 ms it is Tuned. A gain is a word only the compact detector covered in time. A loss is the reverse. "
            "The interval is the paired difference in percentage points from 5,000 resamples of the 34 speaker groups. "
            "The last column charges the compact detector 12 or 20 ms per update without changing its rules."
        ),
        table(
            [
                "ms",
                "Leader",
                "Compact",
                "Gains",
                "Losses",
                "Net",
                "95% interval",
                "12 / 20 ms cost",
            ],
            probes,
        ),
        "### Why a marked word was missed",
        (
            "The first three columns after the preview divide the missed deadlines into disjoint groups. Untouched words and extra alerts describe different outcomes. "
            "Extra alerts here are unmatched on clips containing target words. Leaked time counts target audio that remained after the opening sound."
        ),
        table(
            [
                "ms",
                "No match",
                "Started late",
                "Stopped early",
                "Untouched",
                "Extra alerts",
                "Leaked s",
            ],
            errors,
        ),
        failure_review(summary),
        "### What each training run contributed",
        (
            "The asterisk marks the pick frozen on 9,196 development clips with 764 targets. "
            "The labels-only control uses the same architecture. Original provides three acoustic scores on aligned ticks. "
            "Tuned provides all 15 tasks at every tick. Both averages the two teaching losses. Both + features also predicts intermediate activations. "
            "Epoch four updates just the classifier. Epoch six includes two passes updating the speech network. One training seed limits conclusions about reproducibility."
        ),
        table(
            [
                "ms",
                "Teacher",
                "Epoch",
                "Timely",
                "Untouched",
                "Ordinary",
                "Similar",
                "Result",
            ],
            primary,
            2,
        ),
    ]
    if pairs_path.is_file():
        pairs = read(pairs_path)
        assert pairs["source"] == student_results.sha(path)
        assert pairs["script"] == student_results.sha(
            ROOT / "scripts/student_contrasts.py"
        )
        for ms in reversed(DELAYS):
            for comparison, info in pairs["contrasts"][str(ms)].items():
                left, right = comparison.split("-to-")
                counts = info["counts"]
                lo, hi = info["intervals"]["targets"]["passPP"]
                contrasts.append(
                    [
                        ms,
                        names[left] + " → " + names[right],
                        counts["addedPass"],
                        counts["lostPass"],
                        f"{counts['netPass']:+d}",
                        f"{lo:+.1f} to {hi:+.1f}",
                        f"{counts['ordinary']:+d} / {counts['confusable']:+d}",
                    ]
                )
        parts.extend(
            [
                "### Did the teachers change which words were caught?",
                (
                    "Read each arrow as a change from the first training run to the second, keeping the same 938 words. "
                    "Positive net catches are helpful. Positive alert changes are unwanted. The paired intervals describe speaker variation for each comparison, without adjustment for multiple comparisons. "
                    "Each run kept its own development-selected epoch and rule."
                ),
                table(
                    [
                        "ms",
                        "Comparison",
                        "Gained",
                        "Lost",
                        "Net",
                        "95% interval, pp",
                        "Δ ordinary / similar",
                    ],
                    contrasts,
                    2,
                ),
            ]
        )
    parts.extend(
        [
            "### What if we tighten the alert budget?",
            (
                "Both policies were frozen before testing. Each cell gives timely catches followed by ordinary and soundalike alerts. "
                "Tighter development limits can select a different epoch, evidence mix, amount of smoothing or threshold. "
                "The test limits are the same for both. A tighter development budget can still produce more errors on another sample. These checks do not replace the primary picks."
            ),
            table(
                ["ms", "Teacher", "Epochs", "Primary", "Stricter", "Stricter result"],
                strict,
                2,
            ),
        ]
    )
    return "\n\n".join(parts)


def vocabulary_table(data):
    named = {
        "fuck": "f***",
        "fucking": "f***ing",
        "shit": "s***",
        "bitch": "b****",
        "asshole": "a******",
        "damn": "d***",
    }
    rows = []
    for word, masked in named.items():

        def count(tag, word=word):
            cells = cell(data, tag, 500)
            return (
                next(iter(cells.values()))["classes"].get(word, {}).get("n", 0)
                if cells
                else "—"
            )

        def outcome(ms, word=word):
            c = cell(data, "old", ms)
            return " / ".join(
                str(c[k]["classes"][word]["accepted"]) for k in ("staged", "rapid")
            )

        rows.append(
            [
                f"`{masked}`",
                count("old"),
                *(outcome(ms) for ms in DELAYS),
                count("held"),
                count("other"),
                count("mfa"),
                count("long"),
            ]
        )
    return table(
        [
            "Spelling",
            "Old n",
            "100 ms",
            "250 ms",
            "500 ms",
            "New 22",
            "Other 77",
            "Interviews",
            "Conversations",
        ],
        rows,
    )


def render(data):
    pending = [
        SETS[t] for t in ORDER if not all(both(cell(data, t, ms)) for ms in DELAYS)
    ]
    parts = []
    if pending:
        parts.append(
            "Pending paired replays include "
            + ", ".join(pending)
            + ". Tables show only completed measurements."
        )
    parts.extend(
        [
            "### Original versus tuned on the earlier 938 words",
            "Each pair lists **original / tuned**. These counts separate timing changes from changes in speech recognition.",
            clock_table(data),
            "### Playback tradeoffs on those same words",
            "Here and below, app timing assumes a precomputed edit. Leaked seconds measure target audio audible after the first sound. Outside seconds measure audio removed outside marked words on these clips. Raw alerts are on the original ordinary / soundalike sets of 10.357 and 1.875 hours. Counts above either historical ceiling remain visible for comparison.",
            baseline_table(data),
            "### Which words account for the gap?",
            "The three delay columns show timely mutes for original / tuned under app rules on the earlier benchmark. The final four columns count available new examples. The short and long F-word forms use one shared detector class.",
            vocabulary_table(data),
            concentration(data),
            "### Independent speech",
            "Pairs list **original / tuned**. The last columns compare the same targets. A positive difference favors original Nemotron. The interval is in percentage points, conditional on the few source groups represented. All timing and speech labels are automatic.",
            independent_table(data),
            "### Interrupted clean speech",
            "Raw counts include end padding. Audible alerts touch a real sample. The agreed subset excludes one 5.58-second ordinary clip where the second recognizer transcribed ‘damn’ and the source transcript contained no target. Both original Nemotron and Earlybird predicted this word near 2.5 seconds. The remaining 4,919 ordinary clips have 5.944 hours of audio. All 840 soundalikes agreed. Rates, cuts, paired intervals and decisions use the full sets, keeping the ambiguous case. Multiple alerts can create a single cut.",
            clean_table(data),
            compact_comparison(data),
            cutoff_table(data),
            "### Details by source",
            "Other timing holds word ends fixed for the interview phoneme check. For conversations it substitutes independent word and first-sound estimates where available. All source totals remain separate.",
            all_measures(data),
            "### Stability when the audio starts a little later",
            "The last column restricts the original start to clips where the recognizer agrees on the list of target words. The four offsets reuse the same words.",
            timing_table(data),
            "### What if we allow less of the first sound?",
            "A supplementary check on the very same app edits. The first three score columns tighten the original first-sound allowance to zero, at most 60 ms or at most 100 ms. They never allow audio beyond the marked first phoneme. The final column counts primary successes where the matched cut starts at least halfway through the marked word. Other overlapping edits could have covered it earlier. This changes no threshold, alert or recommendation rule.",
            prefix_table(data),
            after_mute(data),
            "### Does keeping previous speech change outcomes?",
            "Only the joined excerpts are used in the context column. Compare the very same target and packet phase, with earlier speech and later audio replacing the clip boundary.",
            carry_table(data),
            history_table(data),
            "### What the original spelling fallback contributes",
            "For the original detector, these arrows compare its sound checks alone with all checks, including spelling. The fallback can trigger an edit after the first-sound deadline.",
            transfer(data),
            "### Extra alerts during unbroken conversations",
            "The fifth column counts alerts without support from either the source transcript or a second recognizer. A nearby target or related word in either transcript provides support. All extra alerts remain in the totals.",
            conversations(data),
            partners(data),
            "### Swift replay on the Mac",
            "All three delays share one scan. Count only the original start of each clip and divide its duration by active computation time, including the final flush and excluding deliberately scheduled pauses. An 80 ms packet contains four decisions for Tuned. A slow packet need not cause a stall when the player is ahead. These Mac measurements cannot establish sustained iPhone throughput or battery use.",
            speed_table(data),
            "### Incremental compact detector on the Mac",
            "Warm single-stream time through the decision on the same 91 podcast clips, excluding deliberate pauses. The earlier direct model was timed while the Mac was also replaying a phone reference. The E02 checks run in sequence. The compact test rounds the end flush to a multiple of four 80 ms packets. Swift rounds to one packet. Speed counts audio seconds per second of computation. Same means identical class and time in both serial and batch processing.",
            serial_table(),
        ]
    )
    student = student_table()
    if student:
        parts.extend(["### Student comparison on the familiar benchmark", student])
    return "\n\n".join(p for p in parts if p)


def main(check=False):
    content = DOC.read_text()
    assert content.count(START) == content.count(END) == 1
    a, b = content.split(START)
    after = b.split(END)[1]
    data = read(BASE / "phone.json")
    listening_burden.attach(BASE, data)
    for v in data["cells"].values():
        assert all(math.isfinite(x["stats"]["accepted"]) for x in v.values())
    report = render(data)
    summary = phone_tradeoffs.update(DOC, data, a, check)
    first, rest = summary.split("<!-- model speeds begin -->")
    _, suffix = rest.split("<!-- model speeds end -->")
    summary = (
        first
        + "<!-- model speeds begin -->\n"
        + machine_table(data)
        + "\n<!-- model speeds end -->"
        + suffix
    )
    updated = summary + START + "\n" + report + "\n" + END + after
    if check:
        assert updated == content, "Regenerate the phone tables"
    elif content != updated:
        DOC.write_text(updated)
    print("Phone report", len(report.splitlines()), "lines")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(**vars(parser.parse_args()))
