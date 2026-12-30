"""Turn verified measurements into a readable lab appendix, without any refitting."""

from pathlib import Path

from ..nemotune.calibration import rank
from .artifacts import LOCK, locked, work
from .calibrate import FOLDER
from .evaluate import RESULT
from .export import save
from .history import previous_audio
from .paths import BUDGETS, OUT, ROOT, digest, read

GRIDS = (10, 20)
DOC = Path("docs/CADENCE20_TABLES.md")


def interval(x):
    return f"{x[0]:+.2f} to {x[1]:+.2f}"


def table(head, rows):
    def line(cells):
        assert len(cells) == len(head)
        return "| " + " | ".join(map(str, cells)) + " |"

    head = head.split("|")
    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows)])


def fp(x):
    return f"{x['ordinary']} / {x['confusable']}"


def brief(x):
    return f"{x['accepted']} · {fp(x)}"


def pair(a, b, key, scale=1):
    def text(x):
        return str(x) if scale == 1 else f"{x / scale:.2f}"

    return text(a[key]) + " → " + text(b[key])


def load():
    lock = locked()
    doc = read(RESULT)
    assert doc["lock"] == digest(LOCK) and lock["trials"] == 2160
    study = {}
    for name in ("audit", "verified", "alignment", "offsets", "service", "shifted"):
        d = read(OUT / (name + ".json"))
        assert d["source"] == digest(RESULT)
        study[name] = d
    path = ROOT / "continuous/test-scores.json"
    assert study["service"]["costs"] == digest(path)
    study["live"] = read(path)
    study["continuity"] = read(OUT / "continuity.json")
    assert study["continuity"]["source"] == digest(path)
    assert study["live"]["lock"] == doc["lock"]
    assert study["shifted"]["trace"] == digest(ROOT / "shifted/complete.json")
    assert study["shifted"]["offsets"] == [0, 20, 40, 60]
    return doc, study


def records(doc, g=10):
    for m in BUDGETS:
        group = doc["results"][str(g)][str(m)]
        new = group["fast-primary"]
        old = group["prior"]["stats"]
        x = new["versus"]["prior"]
        assert new["stats"]["accepted"] - old["accepted"] == x["addedPass"] - x["lostPass"]
        yield m, old, new["stats"], x


def coverage(doc, study, g):
    data, edits, risk, changes, controls, tiers, failure = [], [], [], [], [], [], []
    for m, a, b, x in records(doc, g):
        ci = x["intervals"]
        row = doc["results"][str(g)][str(m)]
        diag = study["audit"]["diagnostics"][str(g)][str(m)]["primary"]
        data.append(
            [
                m,
                pair(a, b, "accepted"),
                f"{100 * b['accepted'] / 938:.1f}%",
                f"{x['netPass']:+}",
                f"+{x['addedPass']} / −{x['lostPass']}",
                interval(ci["targets"]["passPP"]),
                f"{diag['leaveOut'][0]:+} to {diag['leaveOut'][1]:+}",
            ]
        )
        edits.append(
            [
                m,
                *[pair(a, b, k) for k in ("matched", "full", "usable", "open")],
                *[pair(a, b, k, 1000) for k in ("pastMS", "extraMS")],
            ]
        )
        risk.append(
            [
                m,
                pair(a, b, "ordinary"),
                interval(ci["ordinary"]["extraPH"]),
                pair(a, b, "confusable"),
                interval(ci["confusable"]["extraPH"]),
                pair(a, b, "unmatched"),
                "yes" if x["withinAll"] else "no",
            ]
        )
        changes.append(
            [
                m,
                pair(a, b, "ordinaryMS", 1000),
                pair(a, b, "confusableMS", 1000),
                *[
                    " / ".join(str(x["churn"][k][q]) for q in ("both", "new", "lost"))
                    for k in ("ordinary", "confusable")
                ],
            ]
        )
        controls.append(
            [
                m,
                *[
                    brief(row[k]["stats"])
                    for k in ("prior", "old", "slow-primary", "thin-primary", "fast-primary")
                ],
            ]
        )
        tiers.append(
            [
                m,
                *[
                    brief(row["fast-" + t]["stats"])
                    + (" ✓" if row["fast-" + t]["versus"]["prior"]["within"] else " ×")
                    for t in ("strict", "primary", "matched")
                ],
            ]
        )
        f = diag["failure"]
        c = diag["counts"]
        failure.append(
            [
                m,
                *[f[q] for q in ("pass", "unmatched", "lateAtZero", "serviceLate", "short")],
                c["timeCritical"],
                c.get("criticalNew", 0),
            ]
        )
    return [
        f"## {g} ms edit grid",
        "Previous best → primary. A single correct-class alert has to cover the word from the first phoneme boundary through the end. Pass includes full mutes. The last column removes each of the 34 target-bearing groups in turn and shows the range of net counts.",
        table("Delay|On time|Now|Net|Gained / lost|95% change, pp|Leave one out", data),
        "Matched counts correct alerts even if late. Full requires the paired alert to cover the entire word. Union allows any combination of cuts, including accidental overlap, to cover the required part. Open counts completely untouched targets. Residual seconds measure exposed sound beyond the allowance. Outside seconds count all cuts outside marked spans on the timed positive clips.",
        table("Delay|Matched|Full|Union|Open|Residual s|Outside s", edits),
        "False alerts before merging. Rate intervals are paired differences in alerts per hour. The extra column counts unmatched alerts on timed positives. The last column adds that third check to the two primary limits.",
        table("Delay|Ordinary|95% change/h|Soundalikes|95% change/h|Extra|All three pass", risk),
        "The same count can hide different mistakes. For each control group the last two columns give the number of clips affected by both systems, the new system only and the previous system only.",
        table(
            "Delay|Ordinary muted s|Similar muted s|Ordinary, both / new / old|Similar, both / new / old",
            changes,
        ),
        "Each cell gives timely mutes · ordinary / similar false alerts. Old tuned is the previous 80 ms Nemotron at matched sensitivity. Recalibrated and every fourth both use the new representation. The first recalibrates an 80 ms decision rule. The second preserves the rapid detector’s scores, smoothing and threshold.",
        table("Delay|Previous best|Old tuned|80 ms recalibrated|Every fourth|20 ms", controls),
        "Sensitivity checks were selected independently on development speech. A check mark means both historical control limits held on this replay. The primary result stays fixed.",
        table("Delay|Strict|Primary|Less restrictive", tiers),
        "The first five counts partition 938 targets. Late at zero assumes free computation at the recorded decision time. Service late crosses the deadline due to service and queueing. Short means the paired mute ended too soon. Critical is a subset of passes for which waiting until the next standard 80 ms decision would be late even with free computation. New critical restricts those passes to gains over the historical reference.",
        table("Delay|Pass|No match|Late at zero|Service late|Short|Critical|New critical", failure),
    ]


def outcomes(doc, study):
    byword, details, aligns = [], [], []
    x = study["alignment"]
    audit = study["audit"]["diagnostics"]["10"]
    for word in sorted(audit["100"]["primary"]["byWord"]):
        parts = [audit[str(m)]["primary"]["byWord"][word] for m in BUDGETS]
        assert len({v["n"] for v in parts}) == 1
        byword.append(
            [
                word,
                parts[0]["n"],
                *[f"{v['old']} → {v['new']} (+{v['gain']}/−{v['lost']})" for v in parts],
            ]
        )
    for m, a, b, diff in records(doc):
        ci = x["intervals"][str(m)]
        assert ci["groups"] == 34
        details.append(
            [
                m,
                pair(a, b, "full"),
                interval(ci["fullPP"]),
                interval(ci["savedPerWordMS"]),
                interval(ci["extraPerWordMS"]),
            ]
        )
        s, t = x["prior"][str(m)], x["new"][str(m)]
        aligns.append([m, *[pair(s, t, k) for k in ("-40", "0", "40", "agreed", "context")]])
    return [
        "## Where the gains came from",
        "Primary, 10 ms cuts. Parentheses show gained and lost individual words. Several groups are too small to support class-level conclusions.",
        table("Word|Targets|100 ms|250 ms|500 ms", byword),
        "Paired 95% intervals for secondary outcomes. Positive saved milliseconds mean less speech leaked after the opening sound. Positive outside milliseconds mean more audio was removed outside marked words. Both durations use all targets as the denominator.",
        table("Delay|Full|Change, pp|Saved ms / word|Outside ms / word", details),
        "The first three columns move the 930 estimated first-phone boundaries within each word, leaving all decisions unchanged. The last two rescore only the 263 cases where two PocketSphinx alignments agree within 40 ms at the transition and 80 ms at the endpoints. These are correlated automatic alignments. The 263 are a selected subset.",
        table("Delay|40 ms earlier|As marked|40 ms later|263 original|263 alternate", aligns),
    ]


def clocks(doc, study):
    live = study["live"]
    (cost,) = live["processing"].values()
    old = previous_audio("test")
    continuity = study["continuity"]
    checks = []
    timing, fixed, joined, service = [], [], [], []
    for key in ("light", "full", "service", "wait"):
        row = cost[key]
        timing.append(
            [key, f"{row['n']:,}", *[f"{row[k]:.2f}" for k in ("mean", "p50", "p95", "p99")]]
        )
    for m in BUDGETS:
        src = doc["results"]["20"][str(m)]
        fixed.append(
            [
                m,
                *[
                    src[k]["common"]["accepted"]
                    for k in ("prior", "old", "slow-primary", "thin-primary", "fast-primary")
                ],
                src["fast-primary"]["slower"]["accepted"],
            ]
        )
    for g in GRIDS:
        for m in BUDGETS:
            a = old[g][m]
            b = live["results"][str(g)][str(m)]["primary"]
            assert a["words"] == b["words"] == 116
            controls = continuity["results"][str(g)][str(m)]
            v = controls["fast"]
            assert v["recorded"] == b["accepted"]
            checks.append(
                [
                    f"{g} / {m}",
                    *[
                        f"{r['accepted']} · {fp(r['unmatchedByTick'])}"
                        for r in (controls["slow"], controls["thin"], v)
                    ],
                    v["mean_schedule"],
                    v["common"],
                    v["no_compute"],
                ]
            )
            h = study["audit"]["diagnostics"][str(g)][str(m)]["primary"]
            joined.append(
                [
                    f"{g} / {m}",
                    pair(h["oldSubset"], h["subset"], "accepted"),
                    *[pair(a, b, k) for k in ("accepted", "full", "open")],
                    fp(a["unmatchedByTick"]) + " → " + fp(b["unmatchedByTick"]),
                    pair(a, b, "controlMS", 1000),
                    pair(a, b, "pastMS", 1000),
                ]
            )
            t = study["service"]["replay"][str(m)][str(g)]
            base = doc["results"][str(g)][str(m)]["fast-primary"]["stats"]["accepted"]
            service.append([f"{g} / {m}", base, t["min"], t["median"], t["max"], t["zero"]])
    return [
        "## Computation and continuous playback",
        "A separate stream of 236 joined excerpts from these same test clips contains 116 targets. The first two comparisons distinguish replaying those excerpts in isolation from feeding them through without resets. Each row uses the previous best for that delay and grid, then the primary model. Clean alerts are unmatched alerts by input tick. Control seconds count all overlap with clean speech, including spillover. A gap or adjacent clip can receive a late alert. The smaller stream is a stress check on the same material.",
        table(
            "Grid / delay|Isolated|Joined|Full|Open|Ordinary / similar|Control s|Residual s", joined
        ),
        f"Sequential Mac inference took {100 * cost['rtf']:.1f}% of the audio duration in active compute. Timing covers a 320-sample input, cached speech features and the three primary gates, one per delay. The sensitivity checks reuse those same timings. Light ticks refresh the first eight blocks. Full ticks update all 24. Service combines both kinds. Wait includes queued work. Times are milliseconds. The queue exceeded 20 ms on {cost['behind']:,} ticks and reached {cost['maxWait']:.1f} ms at its worst. A late update can catch up before playback. Scheduling, rendering and output hardware are separate.",
        table("Update|Count|Mean|Median|p95|p99", timing),
        "At 250 ms on the joined stream, the direct second classifier passed 59 with the original editor. With 10 ms edit precision its documented range is 59–62. The upper bound gives those same alerts the earliest possible processing time. Its two false-alert counts are 1 / 1. The 54-pass comparison above follows the earlier *clip* leader as planned.",
        "Additional continuous checks use the same sequential score trace and recorded queue. Each cell gives on-time edits · ordinary / similar alerts. The final three columns reprice the 20 ms rule with a constant mean full cost and 8 ms light cost, 8 ms throughout and zero cost.",
        table(
            "Grid / delay|80 ms recalibrated|Every fourth|20 ms|Mean schedule|Common 8 ms|Free",
            checks,
        ),
        "A scalar queue reproduced the full trace. Runs count contiguous periods above the stated processing delay. Cost is the number of single updates taking that long. Wait includes work left over from earlier updates.",
        table(
            "Above ms|Cost|Wait|Runs|Longest run in ticks",
            [
                [t, *[v[k] for k in ("compute", "wait", "runs", "longest")]]
                for t, v in continuity["stalls"].items()
            ],
        ),
        "Replay of the isolated clip decisions using the continuous service trace rotated through 12 phase-aligned positions. This keeps consecutive stalls together. The free column sets service to zero and retains the playback guard. These are timing sensitivity ranges, not confidence intervals.",
        table("Grid / delay|Primary|Measured min|Median|Max|Free", service),
        "Original 20 ms editor. The first five columns give all methods an identical 8 ms service time. The last uses the rapid model with 1.5× the full-update cost and 14 ms per intermediate tick. The old tuned control uses its matched rule, which exceeded the historical limits at some delays.",
        table(
            "Delay|Previous best|Old tuned|80 ms recalibrated|Every fourth|Rapid|Rapid, slow hardware",
            fixed,
        ),
    ]


def shifted(study):
    data, paired, off = [], [], []
    for g in GRIDS:
        for m in BUDGETS:
            label = f"{g} / {m}"
            item = study["shifted"]["results"][str(g)][str(m)]
            for tag, name in [
                ("fast", "20 ms"),
                ("thin", "Every fourth"),
                ("slow", "Recalibrated"),
            ]:
                p = item[tag]
                assert p["all"] + p["some"] + p["none"] == 938
                data.append([label, name, *map(brief, p["alerts"]), p["all"], p["some"], p["none"]])
                if tag != "fast":
                    paired.append(
                        [
                            label,
                            name,
                            *[
                                f"{s['netPass']:+} · {s['ordinary']:+} / {s['confusable']:+}"
                                for s in item["vs" + tag]
                            ],
                        ]
                    )
            x = study["offsets"]["results"][str(g)][str(m)]
            assert x["fast"] == item["fast"]["alerts"][0]
            assert x["slow"][0] == item["thin"]["alerts"][0]
            off.append([label, *map(brief, x["slow"]), x["any"], x["all"], x["denseOnly"]])
    return [
        "## Shift the waveform",
        "Add real silence to the front, shift every label equally and shorten trailing padding. Every pass recomputes speech features and hidden states. The four columns use identical settings and the original service clock. These are four views of the same targets. Each cell gives timely mutes · ordinary / similar false alerts. All, some and none partition the 938 words according to which offsets worked. Historical references are available on the unshifted recordings only.",
        table("Grid / delay|Decisions|0 ms|+20 ms|+40 ms|+60 ms|All|Some|None", data),
        "Paired change for the 20 ms system minus each slower control, on the same shifted waveform. Each cell gives change in timely mutes · change in ordinary / similar false alerts. A positive second or third number costs more false alerts than that control.",
        table("Grid / delay|Control|0 ms|+20 ms|+40 ms|+60 ms", paired),
        "## Shift the opportunity to act",
        "This cheaper diagnostic leaves the waveform and every score fixed. Act only once per 80 ms, first at 20, 40, 60 or 80 ms. The last three columns count words that pass with any schedule, with all four, or exclusively with rapid decisions. Picking the best schedule for each word would require hindsight.",
        table("Grid / delay|20 ms|40 ms|60 ms|80 ms|Any|All|Rapid only", off),
    ]


def budgets(study):
    from .robustness import EXTRA, REPORT, TIERS

    x = read(EXTRA)
    assert x["lock"] == digest(LOCK) and x["shifted"] == digest(REPORT)
    assert x["code"] == digest(Path(__file__).with_name("robustness.py"))
    assert x["grid"] == 10 and x["offsets"] == [0, 20, 40, 60]
    rows = []
    for ms, prefix in x["results"].items():
        for tier in TIERS:
            case = prefix[tier]
            live = study["live"]["results"]["10"][ms][tier]
            for name, hop in (("fast", 20), ("slow", 80)):
                q = case[name]
                if tier == "primary":
                    assert q["alerts"] == study["shifted"]["results"]["10"][ms][name]["alerts"]
                joined = f"{live['accepted']} · {fp(live['unmatchedByTick'])}" if hop == 20 else "—"
                rows.append(
                    [
                        ms,
                        tier,
                        hop,
                        *map(brief, q["alerts"]),
                        q["all"],
                        sum(q["within_caps"]),
                        sum(q["within_three"]),
                        joined,
                    ]
                )
    return [
        "## Sensitivity to the original alert ceilings",
        "Exploratory check after seeing the primary offset study. We replayed all 18 rules already sealed on development, with the same thresholds and stored model scores. Each cell gives on-time targets · ordinary / soundalike alerts, using 10 ms edit precision. Matched was the less restrictive setting. The 80 ms rows recalibrate decisions on the same rapid features.",
        "All counts words passing at all four offsets. Caps gives the number of alignments meeting the two fixed original alert ceilings. Three adds the ceiling for extra alerts on target clips. These ceilings are practical stress tests. Only the first column of results has historical scores on the same recordings at the same alignment. Joined uses a 116-word subset and gives measured results for the 20 ms model. The recalibrated primary joined control appears in the earlier table.",
        table(
            "Delay|Preset|Step|Original|+20 ms|+40 ms|+60 ms|All|Caps / 4|Three / 4|Joined / 116",
            rows,
        ),
    ]


def training(doc, study):
    _, info = work()
    attempts, settings = [], []
    lock = locked()
    for name, h in lock["dev"].items():
        f = FOLDER / name
        assert digest(f) == h
        n = int(f.stem[4:])
        rows = read(f)["rows"]
        for hop in (20, 80):
            picks = [
                max(
                    (r for r in rows if (r["hop"], r["tier"], r["ms"]) == (hop, "primary", m)),
                    key=rank,
                )
                for m in BUDGETS
            ]
            attempts.append(
                [n, f"{info['epochs'][n - 1]['loss']:.5f}", hop, *[brief(q["dev"]) for q in picks]]
            )
    for c in lock["settings"]:
        if c["tier"] == "primary":
            ext = c["extension"]
            hold = (
                f"{ext['threshold']} / {ext['padding']}"
                if isinstance(ext, dict)
                else str(ext) + " fixed"
            )
            settings.append(
                [
                    c["ms"],
                    c["hop"],
                    c["mode"],
                    c["smooth"],
                    c["penalty"],
                    f"{c['threshold']:.6f}",
                    hold,
                ]
            )
    checks = study["verified"]
    rendered = checks["render"]
    return [
        "## Development and checks",
        "Two checkpoints of one training run. Each cell gives passes of 764 · ordinary / similar false alerts at the development primary limits. The loss is the training loss at that epoch. Only epoch eight was selected across all 18 locked choices. The epoch twelve detector was never run on test.",
        table("Epoch|Loss|Decision ms|100 ms|250 ms|500 ms", attempts),
        "Primary settings. Adaptive ends use an activity threshold followed by padding in milliseconds. Fixed ones give only the extension. The saved selection contains full precision.",
        table("Delay|Decision ms|Rule|Smoothing|Class penalty|Threshold|End rule", settings),
        f"One {info['gpu']} completed {checks['training']['steps']:,} updates. The worker recorded {info['seconds']:.2f} seconds including {info['warmupStart']:.2f} before the first training phase. Peak allocation was {info['peak']:.2f} decimal GB. The classifier has {info['head']:,} parameters and the encoder blocks have {info['encoder']:,}. The convolutional front end stayed fixed.",
        f"Checks covered {len(checks['scores'])} result files. Each primary edited clip with any alert was re-rendered from PCM at each grid. Clips repeat across rows.",
        table(
            "Grid / delay|Clips|Alerts|Samples checked",
            [
                [k.replace("-", " / "), v["clips"], v["alerts"], f"{v['samples']:,}"]
                for k, v in rendered.items()
            ],
        ),
        f"Selection SHA-256 `{doc['lock']}`. The [replay guide](CADENCE20_REPLAY.md) describes file verification and the CPU-only workflow.",
    ]


def main():
    from .bird_report import table_text

    doc, study = load()
    assert save() == 66
    paragraphs = [
        "# Twenty millisecond decisions · measurement appendix",
        "[Findings](CADENCE20.md) · [Plan](CADENCE20_PROTOCOL.md) · [Timing supplement](CADENCE20_SHIFT_CHECK.md) · [Aggregate CSV](../artifacts/detection/cadence20/results/aggregate.csv)",
        "All delays and grids are milliseconds. The test has 10,610 clips, 938 timed targets, 10.357 hours of ordinary speech and 1.875 hours of clean soundalikes. Exclude 13 untimed target clips from the two negative sets. We used paired 95% intervals from 5,000 resamples of linked groups. These are descriptive intervals on a repeatedly used benchmark. The words, settings and offsets are not independent trials.",
        "The previous best at 100 ms is adaptive Earlybird. At 250 ms it is the matched tuned Nemotron on the 10 ms grid and the direct second classifier on the 20 ms grid. At 500 ms it is staged Nemotron with text assistance. The grid determines how finely the player can place a cut. The new detector always sees 20 ms of new audio per update.",
        *coverage(doc, study, 10),
        *coverage(doc, study, 20),
        *outcomes(doc, study),
        *clocks(doc, study),
        *shifted(study),
        *budgets(study),
        *table_text(),
        *training(doc, study),
    ]
    text = "\n\n".join(paragraphs) + "\n"
    DOC.write_text(text)
    print(DOC, len(text), "characters")


if __name__ == "__main__":
    main()
