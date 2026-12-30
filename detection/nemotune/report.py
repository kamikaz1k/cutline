"""Render tables from the saved locked runs, with assertions on every comparison."""

import argparse
from pathlib import Path

from ..recovery.evaluate import SUMMARY
from ..recovery.report import ci, pair, table
from .artifacts import LOCK, locked, work
from .audit import AUDIT
from .evaluate import METHODS, SUMMARY_FILE
from .policy import REFERENCES
from .shared import BASE, BUDGETS, digest, read
from .stream import DEST, sources

TABLES = Path("docs/NEMOTRON_FINETUNE_TABLES.md")
LABELS = {
    "adaptive": "Adaptive Earlybird",
    "verifier-matched": "Main verifier",
    "verifier-adaptive_limit": "Verifier at Adaptive limits",
    "direct-adaptive_limit": "Direct at Adaptive limits",
    "nemotron": "Staged Nemotron",
    "tuned-primary": "**Tuned Nemotron**",
    "frozen-primary": "Frozen control",
}
TIERS = {
    "primary": "Primary",
    "strict": "Strict",
    "matched": "Previous matched",
    "adaptive": "Adaptive limits",
}


def score(s, reference):
    within = all(s[k] <= reference[k] for k in ("ordinary", "confusable"))
    return [
        "yes" if within else "no",
        s["accepted"],
        s["full"],
        s["open"],
        s["misses"],
        pair(s),
        s["unmatched"],
        f"{(s['ordinaryMS'] + s['confusableMS']) / 1000:.2f}",
        f"{s['pastMS'] / 1000:.2f}",
    ]


def primary(data, audit):
    overall, settings, paired, uncertainty, wordrows, alarms, collateral = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for ms in BUDGETS:
        k = str(ms)
        rows = data["results"][k]
        reference = REFERENCES[ms]
        old = data["baselines"][k]
        base = old[reference]
        for method in (*METHODS, "frozen-primary", "tuned-primary"):
            s = old[method] if method in old else rows[method]["stats"]
            title = LABELS[method] + (" †" if method == reference else "")
            overall.append([ms, title, *score(s, base)])
            collateral.append(
                [
                    ms,
                    title,
                    pair(s, "PH", 1, 2),
                    pair(s, "MS", 1000, 2),
                    f"{s['extraMS'] / 1000:.2f}",
                    s["untimed"],
                ]
            )
        for family in ("frozen", "tuned"):
            for tier, label in TIERS.items():
                r = rows[family + "-" + tier]
                s = r["stats"]
                assert r["reference"] == reference
                assert r["pass"] == all(s[key] <= base[key] for key in ("ordinary", "confusable"))
                settings.append(
                    [
                        ms,
                        family.title(),
                        label,
                        r["setting"]["name"].removeprefix(family),
                        *score(s, base),
                    ]
                )
        primary = rows["tuned-primary"]
        for tag in dict.fromkeys(
            (reference, "frozen-primary", "adaptive", "nemotron", "verifier-matched")
        ):
            diff = primary["versus"][tag]
            tag_name = LABELS[tag] + (" †" if tag == reference else "")
            paired.append(
                [
                    ms,
                    tag_name,
                    diff["addedPass"],
                    diff["lostPass"],
                    f"{diff['netPass']:+}",
                    diff["rescued"],
                    diff["newOpen"],
                    f"{diff['net']:+}",
                    f"{diff['netMatch']:+}",
                    f"{diff['savedMS'] / 1000:+.2f}",
                ]
            )
            if "intervals" in diff:
                bands = diff["intervals"]
                uncertainty.append(
                    [
                        ms,
                        tag_name,
                        f"{100 * diff['netPass'] / 938:+.2f}",
                        ci(bands["targets"]["passPP"]),
                        ci(bands["targets"]["netPP"]),
                        ci(bands["ordinary"]["extraPH"]),
                        ci(bands["confusable"]["extraPH"]),
                    ]
                )
        for word, changes in sorted(primary["versus"][reference]["words"].items()):
            wordrows.append(
                [
                    ms,
                    word,
                    changes["n"],
                    changes["original"],
                    changes["passed"],
                    f"{changes['passed'] - changes['original']:+}",
                    changes["before"],
                    changes["left"],
                    f"{changes['savedMS'] / 1000:+.2f}",
                ]
            )
        for group, v in audit["measurements"][k]["cleanClips"].items():
            alarms.append([ms, group, v["before"], v["after"], v["both"], v["new"], v["lost"]])
    columns = "Within|On time|Full|Heard|Miss|False|Unpaired|Clean s|Tail s"
    return [
        "## All primary comparisons",
        (
            "† marks each fixed reference. **Within** means neither negative group exceeded its reference. "
            "On time allows the first sound. Full covers the entire word. Both require the correct class. "
            "Heard counts completely audible targets after all edits. Miss counts targets without a matching alert. "
            "Those categories overlap. False counts ordinary / similar alerts before merging. Unpaired counts extra alerts on clips with timed targets. "
            "Clean s is the total duration muted across both negative groups. Tail s is the total target audio still audible after the first sound."
        ),
        table("ms|System|" + columns, overall),
        "## Changes on the same words",
        (
            "Every row compares the primary tuned model with the listed system. Gained and lost count on-time words. "
            "Touched counts previously untouched words now muted at least partly. Escaped counts the reverse. "
            "Fewer heard is their difference. More matches counts the net change in matched words regardless of deadline. Saved s measures the reduction in audible tail speech."
        ),
        table(
            "ms|Against|Gained|Lost|Net on time|Touched|Escaped|Fewer heard|More matches|Saved s",
            paired,
        ),
        "## Sampling uncertainty",
        (
            "Paired 95% percentile intervals from 5,000 resamples of linked recording and speaker groups. "
            "The 938 targets span 34 groups. The first three metrics are percentage points. "
            "Positive values favor the tuned model on those metrics. For excess false alerts per hour, positive means worse. "
            "These intervals condition on the selected training run. They do not cover variation across seeds or model searches."
        ),
        table(
            "ms|Against|Net pp|On time 95%|Fewer heard 95%|Extra ordinary/h|Extra similar/h",
            uncertainty,
        ),
        "## What happened to clean speech",
        (
            "Rates and durations list ordinary / similar. Extra s measures speech muted outside the annotated targets on timed positive clips. "
            "The 13 target clips without timestamps are excluded from target recall and both control groups. Their alerts appear separately."
        ),
        table("ms|System|Alerts/h|Muted s|Extra s|Untimed alerts", collateral),
        "A lower count can mask new mistakes. Each row below counts distinct control clips with at least one alert from the prior winner or the primary tuned model.",
        table("ms|Kind|Previous|Tuned|Shared|New|Removed", alarms),
        "## By word against the previous best",
        "The two F-word forms share one detection class. This table separates the surface forms. Small classes have wide uncertainty.",
        table(
            "ms|Word|n|Prior on time|Tuned on time|Change|Prior heard|Tuned heard|Saved s", wordrows
        ),
        "## All preset limits",
        (
            "The primary comparison was chosen on development data. Other rows show the effect of preselected limits. "
            "They are sensitivity checks. Picking a winner from these test scores would require a new evaluation set."
        ),
        table("ms|Encoder|Preset|Epoch|" + columns, settings),
    ]


def diagnosis(data, audit, selection):
    service, failure, budgets, matched, development, stability = [], [], [], [], [], []
    for ms in BUDGETS:
        k = str(ms)
        v = audit["measurements"][k]
        s = v["failure"]
        failure.append(
            [ms, s["pass"], s["unmatched"], s["intrinsicLate"], s["costLate"], s["short"]]
        )
        timing = v["timing"]
        service.append(
            [
                ms,
                *[timing[str(cost)]["accepted"] for cost in (0, 8, 10, 12, 20, 40)],
                data["results"][k]["tuned-primary"]["stats"]["accepted"],
            ]
        )
        stability.append(
            [
                ms,
                v["gainedGroups"],
                v["lostGroups"],
                " to ".join(f"{x:+}" for x in v["leaveOutRange"]),
            ]
        )
        for method in (*METHODS, "frozen-primary", "tuned-primary"):
            if method in METHODS:
                s = data["common"][k][method]
                p = data["baselines"][k][method]
            else:
                profile = data["results"][k][method]
                s = profile["common"]
                p = profile["stats"]
            budgets.append(
                [
                    ms,
                    LABELS[method],
                    s["accepted"],
                    s["full"],
                    s["open"],
                    p["accepted"],
                    p["full"],
                    p["open"],
                ]
            )
            matched.append(
                [
                    ms,
                    LABELS[method],
                    p["matched"],
                    p["matchedLate"],
                    p["matchedShort"],
                    f"{p['p50']:.1f}",
                    f"{p['p95']:.1f}",
                ]
            )
        for setting in selection["settings"]:
            if setting["ms"] != ms or setting["tier"] != "primary":
                continue
            ext = setting["extension"]
            hold = str(ext) if isinstance(ext, int) else f"{ext['threshold']} / {ext['padding']}"
            d = setting["dev"]
            development.append(
                [
                    ms,
                    setting["name"],
                    setting["mode"],
                    setting["smooth"],
                    setting["penalty"],
                    f"{setting['threshold']:.5f}",
                    hold,
                    d["accepted"],
                    pair(d),
                ]
            )
    c = data["cost"]
    return [
        "## Why the primary detector missed the deadline",
        (
            "Each target appears once. No match means no associated correct-class alert. "
            "Late at zero means the decision tick itself missed the last safe edit even with instantaneous inference. "
            "Service late means the recorded processing allowance pushed the start beyond that deadline. "
            "Short means the edit started in time and ended too soon. The categories use the original selected alerts."
        ),
        table("ms|On time|No match|Late at zero|Service late|Short", failure),
        (
            "A post hoc sensitivity check holds each alert fixed and varies the processing time per update. "
            "The 20 ms safety margin and 20 ms edit grid make coverage change in steps. "
            "Zero is a diagnostic for these decisions, never a forecast for faster hardware."
        ),
        table("ms|0 ms|8 ms|10 ms|12 ms|20 ms|40 ms|Trace", service),
        "## Processing versus playback delay",
        (
            "The trace for the two new systems is the previous FP16 Nemotron timing plus a 1 ms allowance. "
            f"Median {c['p50']:.2f} ms, p95 {c['p95']:.2f} ms and p99 {c['p99']:.2f} ms across {c['n']:,} updates. "
            "Prior systems keep their original replay costs. The common scenario instead charges 8 ms for every system. "
            "The uninterrupted check measures actual service in a separate run."
        ),
        table(
            "ms|System|8 ms on time|8 ms full|8 ms heard|Trace on time|Trace full|Trace heard",
            budgets,
        ),
        "Decision latency is time from word onset to alert readiness, including queueing and processing on the trace. It excludes the playback buffer. Percentiles condition on a matched alert, including late ones.",
        table("ms|System|Matched|Late start|Short end|Median ms|p95 ms", matched),
        "## Sensitivity to the source mix",
        "Each linked speaker group counts once here. The final column gives the net number of on-time words gained over the prior winner when each of the 34 groups is left out in turn.",
        table("ms|Groups gaining|Groups losing|Net change with one group out", stability),
        "## Development decisions",
        (
            "764 timed development occurrences at a fixed 16 ms service cost. The hold column gives a fixed duration or the continuation threshold / padding in ms. "
            "Thresholds here are rounded for display. The [selection file](../artifacts/detection/nemotron-finetune/selection.json) contains exact values."
        ),
        table("ms|Checkpoint|Evidence|Smoothing|Penalty|Threshold|Hold|On time|False", development),
    ]


def continuous(audit):
    output = read(DEST / "test-scores.json")
    prior = read(BASE / "continuous" / "test-scores.json")
    alt = read(BASE / "continuous" / "test-alternatives.json")
    grid = read(DEST / "test-grid.json")
    assert grid["source"] == digest(DEST / "test-scores.json")
    assert prior["source"] == alt["source"] == output["source"]
    assert prior["lock"] == alt["selection"] == digest(BASE / "lock.json")
    assert output["lock"] == digest(LOCK)
    rows, measurements, alerts = [], [], []
    for name, rec in output["processing"].items():
        p = DEST / f"test-{name}.json"
        trace = read(p)
        assert digest(p) == rec["evidence"] and trace["stamp"]["files"] == sources()
        assert trace["trace"] == digest(p.with_suffix(".npz"))
        service = rec["service"]
        assert service["n"] == 14504
        measurements.append(
            [
                name,
                *[f"{service[k]:.2f}" for k in ("p50", "p95", "p99", "mean")],
                f"{service['mean'] / 80:.2f}",
                rec["slow"],
                rec["over80"],
                rec["over250"],
                f"{rec['maxWait']:.1f}",
            ]
        )
    for ms in BUDGETS:
        k = str(ms)
        ref = REFERENCES[ms]
        record = audit["measurements"][k]
        baseline = (
            alt["results"][k]["direct"]
            if ref == "direct-adaptive_limit"
            else prior["results"][k][ref]
        )
        if ref == "nemotron":
            # The staged archive omitted the pair count. grid_stream verifies
            # the original edits before reusing the same alert associations.
            baseline = {**baseline, "matched": grid["results"][k]["baseline"]["matched"]}
        for title, key, original in (
            (LABELS[ref], "upper" if ms == 250 else "baseline", baseline),
            ("Tuned primary", "primary", output["results"][k]["measured"]),
            ("Tuned matched", "matched", output["variants"]["matched"][k]["measured"]),
            ("Tuned strict", "strict", output["variants"]["strict"][k]["measured"]),
        ):
            trace = grid["results"][k][key]
            counts = trace["unmatchedByTick"]
            assert trace["matched"] == original["matched"]
            assert sum(counts.values()) == trace["alerts"] - trace["matched"]
            alerts.append(
                [
                    ms,
                    title,
                    counts["ordinary"],
                    counts["confusable"],
                    counts["target"],
                    counts["gap"],
                    sum(counts.values()),
                ]
            )
        new = output["results"][k]
        for title, info, iso in (
            (LABELS[ref], baseline, record["priorSubset"]),
            ("**Tuned Nemotron**", new["measured"], record["subset"]),
            ("Tuned, strict", output["variants"]["strict"][k]["measured"], None),
            ("Tuned, matched", output["variants"]["matched"][k]["measured"], None),
            ("Tuned at fixed 8 ms", new["common"], None),
            ("Tuned without queue", new["noQueue"], None),
        ):
            assert info["words"] == 116
            rows.append(
                [
                    ms,
                    title,
                    iso["accepted"] if iso else "—",
                    info["accepted"],
                    info["full"],
                    info["open"],
                    info["matched"],
                    f"{info['controlMS'] / 1000:.2f}",
                    f"{info['pastMS'] / 1000:.2f}",
                ]
            )
    return [
        "## Uninterrupted playback",
        (
            f"The same {output['samples'] / 960000:.2f} minutes and 236 excerpts as the preceding study. The 116 timed words here also appear in the main test. "
            "Isolated gives the number covered on time on this exact subset with clip resets. The other columns use one stream with no resets. "
            "Prior and tuned detectors ran separately on the Mac. The strict and matched variants replay the same measured step times for their respective encoders. Control seconds measure muted time on negative excerpts, including possible boundary spillover. The small subset cannot establish a new false-alert rate."
        ),
        table("ms|System|Isolated|On time|Full|Heard|Matched|Control s|Tail s", rows),
        (
            "Unmatched alerts on the continuous stream, grouped by the excerpt playing at the input tick. "
            "There are 60 ordinary and 60 similar-sounding excerpts. Alerts associated with a preceding word are excluded. "
            "A mute can extend into adjacent speech, so control duration and control alert counts need not move together. "
            "The counts are independent of the mute grid. The continuous subset is a check on the main benchmark."
        ),
        table("ms|System|Ordinary|Similar|Target clips|Gaps|Total", alerts),
        (
            "Each update included newly arrived PCM, the causal encoder, the CPU head and all primary rules using that checkpoint. "
            "The test excludes warmup and deliberate pacing. It simulates a serial queue at the original arrival times. "
            "RTF divides mean service time by 80 ms. Slow counts individual steps exceeding 80 ms. Queue columns count total service plus backlog exceeding the indicated time."
        ),
        table(
            "Checkpoint|Median|p95|p99|Mean|RTF|Slow|Queue >80|Queue >250|Max wait ms", measurements
        ),
    ]


def grid_checks(data, include_stream):
    from .evaluate import REPORT
    from .precision import PRECISION

    grid = read(PRECISION)
    prior = read(REPORT / "prior-grid.json")
    assert grid["source"] == digest(SUMMARY_FILE) and prior["inputs"] == digest(PRECISION)
    rows = []
    changes = []
    for ms in BUDGETS:
        k = str(ms)
        old = prior["results"][k]
        assert len(old) == 25
        current = grid["results"][k]
        before = current["prior"]
        assert old[REFERENCES[ms]] == before
        assert before["accepted"] == max(
            s["accepted"]
            for s in old.values()
            if all(s[c] <= old["adaptive"][c] for c in ("ordinary", "confusable"))
        )
        for tier in ("primary", "matched"):
            here = current[tier]
            prev = data["results"][k]["tuned-" + tier]
            stats = here["stats"]
            assert all(
                stats[q] == prev["stats"][q]
                for q in ("ordinary", "confusable", "unmatched", "matched")
            )
            rows.append(
                [
                    ms,
                    TIERS[tier],
                    before["accepted"],
                    stats["accepted"],
                    f"{here['versus']['netPass']:+}",
                    "yes" if here["versus"]["within"] else "no",
                    stats["full"],
                    stats["open"],
                    pair(stats),
                    pair(before),
                    ci(here["intervals"]["targets"]["passPP"]),
                ]
            )
    v = grid["results"]["250"]["matched"]
    p = grid["results"]["250"]["prior"]
    for word, r in sorted(v["versus"]["words"].items()):
        changes.append(
            [
                word,
                r["n"],
                r["original"],
                r["passed"],
                f"{r['passed'] - r['original']:+}",
                r["before"],
                r["left"],
                f"{r['savedMS'] / 1000:+.2f}",
            ]
        )
    alt = data["results"]["250"]["tuned-matched"]
    alerts = v["intervals"]
    ctrl = grid["results"]["250"]["frozenMatched"]
    shift = v["churn"]
    summary = [
        "## Exploratory 10 ms mute starts",
        (
            "This check followed the main test. The new edit rule rounds each start up to the next 10 ms boundary inside the same audio block. "
            "It retains the 20 ms safety margin, classifier update times, hold duration, processing costs, serial queue and alert thresholds. "
            "An edit can start at most 10 ms earlier. No new detection is created. "
            "All 18 historical systems and seven layer experiments were also checked on the finer grid. The best eligible prior system at each delay was unchanged. "
            "Each row compares with the old winner using the same finer grid. The last column is the paired 95% interval in percentage points."
        ),
        table(
            "ms|Preset|Prior|Tuned|Change|Within|Full|Heard|False|Prior false|95% interval", rows
        ),
        (
            f"At 250 ms the matched preset went from {alt['stats']['accepted']} to {v['stats']['accepted']} on time. "
            f"The comparison with Direct at 10 ms includes {v['versus']['addedPass']} gained and {v['versus']['lostPass']} lost. "
            f"The 95% interval for the original 20 ms comparison was {ci(grid['results']['250']['matched20CI']['targets']['passPP'])} points. "
            f"For both grids the false-alert rate difference intervals are {ci(alerts['ordinary']['extraPH'])} ordinary and {ci(alerts['confusable']['extraPH'])} similar alerts per hour. "
            f"At 10 ms the new detector muted {(v['stats']['ordinaryMS'] + v['stats']['confusableMS']) / 1000:.2f} s of controls against {(p['ordinaryMS'] + p['confusableMS']) / 1000:.2f} s. "
            f"It muted {v['stats']['extraMS'] / 1000:.2f} s outside the targets on timed positive clips against {p['extraMS'] / 1000:.2f} s."
        ),
        table(
            "Word|n|Prior on time|Tuned on time|Change|Prior heard|Tuned heard|Tail s saved",
            changes,
        ),
        f"The frozen encoder with its own matched preset covered {ctrl['stats']['accepted']} words with {pair(ctrl['stats'])} false alerts. Tuning gained {ctrl['versus']['netPass']} words. The paired 95% interval for the change was {ci(ctrl['intervals']['targets']['passPP'])} percentage points. Each encoder used its own development-selected rule.",
        "The matched preset trades some old false alerts for new ones. The distinct clip counts below hold for both mute grids at 250 ms.",
        table(
            "Control|Previous clips|Tuned clips|Both|New|Removed",
            [
                [key, *[v[k] for k in ("before", "after", "both", "new", "lost")]]
                for key, v in shift.items()
            ],
        ),
        "These results are sensitive to onset alignment. All 938 word starts lie on the 20 ms grid and 468 first-sound boundaries fall halfway between its ticks. This is an engineering hypothesis to validate on new audio.",
    ]
    if include_stream:
        rec = read(DEST / "test-grid.json")
        assert rec["source"] == digest(DEST / "test-scores.json")
        live = []
        for ms in BUDGETS:
            k = str(ms)
            block = rec["results"][k]
            if ms == 250:
                refs = [
                    ("Prior, original grid", block["lower"]),
                    ("Prior upper bound", block["upper"]),
                ]
            else:
                refs = [(LABELS[REFERENCES[ms]], block["baseline"])]
            for label, s in [
                *refs,
                ("Tuned primary", block["primary"]),
                ("Tuned matched", block["matched"]),
            ]:
                live.append(
                    [
                        ms,
                        label,
                        s["accepted"],
                        s["full"],
                        s["open"],
                        f"{s['controlMS'] / 1000:.2f}",
                        f"{s['pastMS'] / 1000:.2f}",
                    ]
                )
        summary.extend(
            [
                "### Same uninterrupted excerpts with 10 ms starts",
                (
                    "The 250 ms Direct run retained edits but did not save every CPU time. Its original coverage is a lower bound on the same alerts with finer starts. A 1 ms charge at every update gives the earliest possible edit at 10 ms resolution for any positive service time. This gives an upper bound on matched coverage. "
                    "All other systems use their own retained per-update or per-alert timing. The tuned 10 ms player also reproduced every scored output sample with its bounded queue."
                ),
                table("ms|System|On time|Full|Heard|Control s|Tail s", live),
            ]
        )
    return summary


def shared_timing():
    from .precision import PRECISION
    from .timing import TIMING

    stress = read(TIMING)
    assert stress["source"] == digest(SUMMARY_FILE)
    assert stress["evidence"] == digest(DEST / "test-tuned8.json")
    full = stress["fullWords"]
    assert full["passPP"] == read(PRECISION)["results"]["250"]["matched20CI"]["targets"]["passPP"]
    rows = []
    for grid in ("20", "10"):
        for key, label in (
            ("prior", "Direct"),
            ("tuned-primary", "Tuned primary"),
            ("tuned-matched", "Tuned matched"),
        ):
            result = stress["results"][key][grid]
            rows.append(
                [
                    grid,
                    label,
                    *[int(result[k]) for k in ("fixed8", "fixed13", "fixed21")],
                    f"{result['serviceOnly']:.1f}",
                    f"{result['withQueue']:.1f}",
                ]
            )
    return [
        "## Complete word mutes at 250 ms",
        (
            f"On the original grid the matched preset fully muted {full['gained']} words that Direct had only partly muted or left audible. It lost full coverage on {full['lost']}. "
            f"The paired 95% interval for the change was {ci(full['fullPP'])} percentage points across {full['groups']} linked speaker groups. "
            "This secondary outcome is stricter than allowing the first sound through. The two measures can move in different directions."
        ),
        "## How sensitive is the 250 ms result to processing time?",
        (
            "This diagnostic applies identical costs to all three detectors. It reuses the 938 isolated words, their alerts and the five subsequent opportunities to extend a mute. "
            "Each of the first three columns fixes service at the indicated time. For the last two columns, each alert is placed at every possible starting point of a six-update window from the 250 ms Mac measurement. "
            "The last column includes the actual serial backlog. The preceding column omits that backlog. "
            "The final two columns are expected on-time counts under those assumptions. They are not further measurements of the detectors on new audio."
        ),
        table("Edit ms|System|8 ms|13 ms|21 ms|Service only|With queue", rows),
        (
            f"The {stress['windows']:,} timing windows overlap. {stress['queueLe10']:.1%} of the updates were ready within 10 ms of arrival and {stress['queueLe20']:.1%} within 20 ms. "
            "This assumes the timing distribution is independent of the word and the point in the clip. "
            "Direct normally uses a smaller model. Giving it the same costs is only a check on decision timing. "
            "Changing processing costs cannot change the count of alerts prior to editing."
        ),
    ]


def main(include_stream=True):
    selection = locked()
    data = read(SUMMARY_FILE)
    audit = read(AUDIT)
    folder, _ = work()
    assert (
        digest(SUMMARY_FILE) == audit["source"]
        and digest(LOCK) == data["lock"]
        and digest(SUMMARY) == data["prior"]
    )
    assert selection["trials"] == 2880
    blocks = [
        "# Fine-tuning Nemotron for earlier detection",
        "[Summary](NEMOTRON_FINETUNE.md) · [Protocol](NEMOTRON_FINETUNE_PROTOCOL.md) · [Replay](NEMOTRON_FINETUNE_REPLAY.md)",
        (
            "All 10,610 test clips. 938 timed words, 930 with a first-sound alignment. The other eight require the entire word. "
            "Ordinary speech covers 10.3573 hours and the separate soundalike set covers 1.8751 hours. "
            "Each delay is an added playback buffer. The model has access only to audio received by its decision tick."
        ),
        *primary(data, audit),
        *diagnosis(data, audit, selection),
    ]
    if include_stream:
        blocks += continuous(audit)
    blocks += grid_checks(data, include_stream)
    if include_stream:
        blocks += shared_timing()
    blocks += [
        "## Provenance",
        f"Training run `{folder.name}`, development selection `{digest(LOCK)}` and [test comparison](../artifacts/detection/nemotron-finetune/results/comparison.json) `{digest(SUMMARY_FILE)}`.",
        "Generated by [report.py](../detection/nemotune/report.py) from the local replay and [timing audit](../detection/nemotune/audit.py).",
    ]
    TABLES.write_text("\n\n".join(blocks) + "\n")
    print(TABLES, len(blocks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips-only", action="store_true")
    main(not p.parse_args().clips_only)
