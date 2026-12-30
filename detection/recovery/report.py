"""Render the preselected comparisons. No fitting or selection happens here."""

import argparse
from pathlib import Path

from ..bird_io import digest, read
from .calibrate import LOCK, locked
from .common import OUT, PILOT, publish
from .evaluate import PRIMARY, SUMMARY
from .probe_eval import locked as probe_lock

TABLES = Path("docs/EARLYBIRD_RECOVERY_TABLES.md")
SHORT = {
    "adaptive": "eb",
    "nemotron": "nm",
    PRIMARY: "v",
    "verifier-adaptive_limit": "a",
    "verifier-guarded": "g",
    "verifier-preserve": "p",
    "direct-adaptive_limit": "d",
    "wait-adaptive_limit": "w",
}
MODELS = {
    "adaptive": "Adaptive Earlybird",
    PRIMARY: "With verifier",
    "nemotron": "Staged Nemotron",
    "verifier-adaptive_limit": "Adaptive limits",
    "verifier-guarded": "Conservative",
    "verifier-preserve": "Extra route",
    "threshold-matched": "Threshold only",
    "rebalance-matched": "Class penalty allowed",
    "direct-matched": "Second direct head",
    "wait-matched": "Wait another tick",
    "scores-matched": "Scores",
    "taps-matched": "Scores + taps",
    "spectrum-matched": "Scores + spectrum",
    "all-matched": "Scores + taps + spectrum",
    "threshold-adaptive_limit": "Threshold only, adaptive limits",
    "rebalance-adaptive_limit": "Class penalty allowed, adaptive limits",
    "direct-adaptive_limit": "Second direct head, adaptive limits",
    "wait-adaptive_limit": "Wait another tick, adaptive limits",
}
INPUTS = {
    "early20": "Stock Earlybird taps",
    "middle": "Nemotron 16",
    "final": "Nemotron 24",
    "both": "16 + 24",
    "sound": "16 + 24 + spectrum",
    "cross": "16 + 24 + Earlybird scores",
    "combined": "16 + 24 + scores + spectrum",
}
CORE = ("adaptive", PRIMARY, "nemotron")


def speed():
    history = read(PILOT / "run-04/history.json")
    train = read(OUT / "training.json")
    timing = read(OUT / ("work-" + train["recipe"][:12]) / "timing.json")
    assert timing["recipe"] == train["recipe"] and len(history) == 12
    batch = timing["timing"]
    assert [t["batches"] for t in batch] == [500, 500]
    mac = sum(t["train"] for t in history[:2])
    remote = sum(t["seconds"] for t in batch)
    return {
        "mac_s": mac,
        "modal_s": remote,
        "speed": mac / remote,
        "mean_speed": sum(t["train"] for t in history) / len(history) * len(batch) / remote,
        "upload_s": read(OUT / "transfer.json")["seconds"],
    }


def counters(info, probes):
    """Only aggregate numerical data leave the analysis directory."""
    counts = {
        "finished": 1,
        "listen": 1,
        "test_clips": info["clips"],
        "targets": info["results"]["100"]["adaptive"]["stats"]["n"],
        **speed(),
    }
    for key, value in info["hours"].items():
        counts[key + "_hours"] = value

    def copy(prefix, r, keys):
        for key in keys:
            counts[prefix + "_" + key] = r[key]

    for ms, group in info["results"].items():
        for key, short in SHORT.items():
            r = group[key]
            copy(
                short + ms,
                r["stats"],
                ("open", "accepted", "full", "ordinary", "confusable", "unmatched"),
            )
            if key not in ("adaptive", "nemotron"):
                for ref in ["adaptive", "nemotron"]:
                    change = r[ref]
                    for col, field in (
                        ("rescued", "rescued"),
                        ("lost", "newOpen"),
                        ("pass", "rescuedPass"),
                    ):
                        counts[short + ms + "_" + SHORT[ref] + "_" + col] = change[field]
    if probes:
        for key, steps in probes.items():
            for ms, row in steps.items():
                copy("f_" + key + ms, row, ("accepted", "ordinary", "confusable"))
        counts["layers_ready"] = 1
    if (OUT / "probe/processing.json").exists():
        costs = read(OUT / "probe/processing.json")
        assert (
            costs["probes"] == digest(OUT / "probe/lock.json") and costs["test"] == info["replay"]
        )
        for ms, group in costs["results"].items():
            copy(
                "pair" + ms, group["both"]["replay"], ("accepted", "ordinary", "confusable", "open")
            )
        counts["projected"] = 1
    if (OUT / "continuous/test-layers-scores.json").exists():
        cost = read(OUT / "continuous/test-layers-scores.json")
        assert cost["evidence"] == digest(OUT / "continuous/test-layers.json")
        stream = read(OUT / "continuous/test-scores.json")
        comparison = stream["results"]
        if (OUT / "continuous/test-alternatives.json").exists():
            alt = read(OUT / "continuous/test-alternatives.json")
            assert alt["source"] == stream["source"] and alt["selection"] == stream["lock"]
            for ms, by_kind in alt["results"].items():
                for key in ("direct", "wait"):
                    comparison[ms][key + "-adaptive_limit"] = by_kind[key]
            counts["continuous_choices"] = 1
        for ms, group in cost["results"].items():
            copy("cont_pair" + ms, group["measured"], ("accepted", "open", "controlMS"))
            for key in comparison[ms]:
                copy(
                    "cont_" + SHORT[key] + ms,
                    comparison[ms][key],
                    ("accepted", "open", "controlMS"),
                )
        if (OUT / "continuous/test-audit.json").exists():
            audit = read(OUT / "continuous/test-audit.json")
            assert audit["source"] == stream["source"] and audit["traces"] == cost["evidence"]
            processing = audit["processing"]["250"]
            assert processing["measured"]["accepted"] == counts["cont_pair250_accepted"]
            counts["cont_service"] = processing["serviceOnly"]["accepted"]
            counts["cont_fixed"] = processing["common"]["accepted"]
            counts["cont_steps"] = cost["cost"]["n"]
            counts["cont_late"] = audit["over80"]
        counts["continuous_complete"] = 1
    return counts


def table(colnames, rows):
    head = colnames.split("|")
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    for data in rows:
        assert len(data) == len(head), (head, data)
        lines.append("| " + " | ".join(map(str, data)) + " |")
    return "\n".join(lines)


def pair(s, suffix="", scale=1, digits=0):
    return " / ".join(f"{s[k + suffix] / scale:.{digits}f}" for k in ("ordinary", "confusable"))


def ok(entry):
    return "yes" if entry["within"] else "no"


def ci(interval):
    return f"{interval[0]:+.2f} to {interval[1]:+.2f}"


def metric(ms, name, s):
    return [
        ms,
        name,
        s["open"],
        s["accepted"],
        s["full"],
        s["misses"],
        pair(s),
        f"{s['pastMS'] / 1000:.2f}",
    ]


def uninterrupted(stream):
    """Include optional follow-up runs only when they use the same unbroken audio."""
    root = OUT / "continuous"
    extra = layers = None
    if (root / "test-alternatives.json").exists():
        extra = read(root / "test-alternatives.json")
        assert extra["selection"] == stream["lock"] and extra["source"] == stream["source"]
    if (root / "test-layers-scores.json").exists():
        layers = read(root / "test-layers-scores.json")
        receipt = root / "test-layers.json"
        meta = read(receipt)
        assert layers["evidence"] == digest(receipt) and meta["pcm"] == stream["source"]
        assert meta["lock"] == digest(OUT / "probe/lock.json")
        assert meta["sha"] == digest(root / "test-layers.npz")

    for ms, items in stream["results"].items():
        systems = [(MODELS[k], items[k]) for k in CORE]
        if extra:
            for key in ("direct", "wait"):
                systems.append((MODELS[key + "-adaptive_limit"], extra["results"][ms][key]))
        if layers:
            systems.append(("Nemotron 16 + 24", layers["results"][ms]["measured"]))
        for name, s in systems:
            assert s["words"] == 116
            yield [
                ms,
                name,
                s["open"],
                s["accepted"],
                s["full"],
                f"{s['pastMS'] / 1000:.2f}",
                f"{s['controlMS'] / 1000:.2f}",
            ]


def render(info, probes, stream):
    rows = info["results"]

    def select(names=CORE):
        for ms, group in rows.items():
            for k in names:
                yield ms, k, group[k], group[k]["stats"]

    n = rows["100"]["adaptive"]["stats"]["n"]
    a, b = (info["hours"][k] for k in ("ordinary", "confusable"))
    blocks = [
        "# Playback and detection results",
        "[Interpretation](EARLYBIRD_RECOVERY.md) · [Protocol](EARLYBIRD_RECOVERY_PROTOCOL.md) · [Source sensitivity](EARLYBIRD_RECOVERY_AUDIT.md) · [Feature study](EARLYBIRD_FEATURES.md) · [Processing cost](EARLYBIRD_FEATURE_COSTS.md)",
        f"Same {info['clips']:,} clips, {n} timed targets and three playback delays in milliseconds. Every pair of control counts lists ordinary speech first ({a:.3f} h) and similar-sounding speech second ({b:.3f} h). Limits are tested independently, using alert counts before merging edits. A tie in counts can hide different alerts or different amounts of audio removed.",
        "## Measured processing costs",
        "**Audible** counts words with no edit at all. **Covered** counts correct-class edits spanning at least the end of the first phoneme through the end of the word. **Full** requires a correct-class edit from the start. **Undetected** counts words without a matching alert even if some audio was incidentally muted. **Beyond** sums seconds still audible after the first sound. The columns overlap.",
    ]
    cols = "ms|System|Audible ↓|Covered ↑|Full ↑|Undetected ↓|False ↓|Beyond (s) ↓"
    blocks.append(table(cols, (metric(ms, MODELS[k], s) for ms, k, _, s in select())))
    blocks.extend(
        [
            "## Which words changed?",
            "Compare the main verifier against the named reference. **Rescued** counts previously untouched words with any new overlap. **Incidental** counts those with no matching edit overlapping the word. **Half** and **On time** count rescues with at least half muted and with correct first-sound coverage, respectively. **Lost** counts newly untouched words. **Net** subtracts lost from rescued. **Limits** passes only if neither control count increased.",
        ]
    )

    def delta():
        for ms, _, entry, _ in select([PRIMARY]):
            for ref in ("adaptive", "nemotron"):
                c = entry[ref]
                yield (
                    ms,
                    MODELS[ref],
                    c["rescued"],
                    c["rescuedIncidental"],
                    c["halfMuted"],
                    c["rescuedPass"],
                    c["newOpen"],
                    c["net"],
                    f"{c['savedMS'] / 1000:+.2f}",
                    ok(c),
                )

    blocks.append(
        table(
            "ms|Against|Rescued|Incidental|Half|On time|Lost|Net|Beyond saved (s)|Limits", delta()
        )
    )

    def semantic():
        for ms, _, entry, _ in select([PRIMARY]):
            for ref in ("adaptive", "nemotron"):
                c = entry[ref]
                yield (
                    ms,
                    MODELS[ref],
                    c["addedMatch"],
                    c["lostMatch"],
                    c["netMatch"],
                    c["addedPass"],
                    c["lostPass"],
                    c["netPass"],
                )

    blocks.extend(
        [
            "The next table counts correct-class alerts. The second triplet adds the first-phoneme and through-end requirement. Gains and losses can involve previously partial edits.",
            table(
                "ms|Against|Detected +|Detected −|Net|Covered +|Covered −|Net covered", semantic()
            ),
            "## Timing and side effects",
            "Arrival measures time from word onset to a matching decision becoming available, before the playback offset. It excludes missed detections. **Ends early** counts matches that started on time but stopped too soon. **Unpaired** counts extra alerts on timed positive clips, including duplicates. **Outside** measures edits beyond all annotated targets on these clips.",
            table(
                "ms|System|Median / P95 arrival (ms)|Late|Ends early|Unpaired|Outside (s)|False/h|Control audio removed (s)",
                (
                    [
                        ms,
                        MODELS[k],
                        f"{s['p50']:.1f} / {s['p95']:.1f}",
                        s["matchedLate"],
                        s["matchedShort"],
                        s["unmatched"],
                        f"{s['extraMS'] / 1000:.2f}",
                        pair(s, "PH", 1, 2),
                        pair(s, "MS", 1000, 2),
                    ]
                    for ms, k, _, s in select()
                ),
            ),
            "## Paired uncertainty",
            "95% percentile intervals from 5,000 paired resamples. Groups keep linked speakers and recordings together. The recording-only analysis is a sensitivity check. Positive differences favor the verifier for fewer audible words and greater coverage, both in percentage points. Positive alert differences mean more false alerts per hour. Wide intervals crossing zero leave the direction unresolved.",
        ]
    )

    def intervals():
        for ms, _, entry, _ in select([PRIMARY]):
            for ref in ("adaptive", "nemotron"):
                for unit in ("speaker", "recording"):
                    c = entry[ref]["intervals"][unit]
                    r = c["targets"]
                    yield (
                        ms,
                        MODELS[ref],
                        "linked" if unit == "speaker" else "recording",
                        r["groups"],
                        ci(r["netPP"]),
                        ci(r["passPP"]),
                        ci(c["ordinary"]["extraPH"]),
                        ci(c["confusable"]["extraPH"]),
                    )

    blocks.append(
        table(
            "ms|Against|Unit|Target groups|Fewer audible|More covered|Ordinary/h|Similar/h",
            intervals(),
        )
    )
    blocks.extend(
        [
            "## Same processing time for everyone",
            "Fixed 8 ms per decision update, with unchanged decisions and playback editor. This comparison separates processing times from detection differences.",
            table(cols, (metric(ms, MODELS[k], entry["common"]) for ms, k, entry, _ in select())),
            "## Other frozen configurations",
            "All were chosen on development. These are diagnostic comparisons. A favorable test result here is a hypothesis for a fresh set of shows. The direct head uses the same architecture with no first-stage scores. All second heads below combine evidence with the adaptive detector. Waiting uses the following available decision to check a candidate. Each row gets its own development threshold.",
            table(
                "ms|Setting|Audible|Covered|Full|Undetected|False|Beyond (s)|Meets adaptive / Nemotron limits",
                (
                    metric(ms, MODELS[k], s)
                    + [ok(entry["adaptive"]) + " / " + ok(entry["nemotron"])]
                    for ms, k, entry, s in select(
                        [key for key in MODELS if key not in ("adaptive", "nemotron")]
                    )
                ),
            ),
            "## By word",
            "Explicit language. Positive net means fewer completely audible words compared with adaptive Earlybird. Small categories can change sharply on a handful of examples.",
            table(
                "ms|Token|Count|Rescued|Lost|Net|Covered before|Covered after|Still audible|Beyond saved (s)",
                (
                    [
                        ms,
                        word,
                        w["n"],
                        w["rescued"],
                        w["lost"],
                        w["rescued"] - w["lost"],
                        w["original"],
                        w["passed"],
                        w["left"],
                        f"{w['savedMS'] / 1000:+.2f}",
                    ]
                    for ms, _, entry, _ in select([PRIMARY])
                    for word, w in sorted(entry["adaptive"]["words"].items())
                ),
            ),
            "## Separate feature experiment",
            "All seven heads see an update every 80 ms, share a 240 ms hold and use 8 ms of processing time. Each sees only the available prefix. No text fallback, no adaptive endpoint. These are diagnostic probes of saved features. Use the first table for the deployed baseline comparison.",
            table(cols, (metric(ms, INPUTS[k], probes[k][ms]) for ms in rows for k in INPUTS)),
            "## Uninterrupted replay",
            "A 19.29-minute stream joins excerpts without resetting state. Its 116 annotated targets overlap the evaluation corpus. Coverage requires matching alerts. Clean time is audio muted on control excerpts. A shorter duration can reflect fewer cuts or shorter cuts. The separate runs have different processing times. The 16 + 24 head uses one full-precision Nemotron encoder without the transcript decoder.",
            table(
                "ms|System|Audible|Covered|Full|Beyond (s)|Clean (s)",
                uninterrupted(stream),
            ),
            "## Reproducibility",
            f"Generated with `python -m detection.recovery.report`. Main configuration digest `{info['lock']}`, test features `{info['replay']}`, timing check `{info['timing']}`. The local results folder also contains clip-level edits for every configuration.",
        ]
    )
    return "\n\n".join(blocks) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    locked()
    probe_lock()
    info = read(SUMMARY)
    stream = read(OUT / "continuous/test-scores.json")
    probes = read(OUT / "probe/conditions.json")
    assert stream["lock"] == info["lock"] == digest(LOCK)
    assert info["replay"] == digest(OUT / "test/receipt.json") and info["timing"] == digest(
        OUT / "timing.json"
    )
    assert set(probes) == set(INPUTS) and info["clips"] == 10610
    assert all(s["stats"]["n"] == 938 for g in info["results"].values() for s in g.values())
    assert all(s["n"] == 938 for g in probes.values() for s in g.values())
    text = render(info, probes, stream)
    TABLES.write_text(text, encoding="utf-8")
    if args.publish:
        publish(**counters(info, probes))
    print(TABLES, digest(TABLES))


if __name__ == "__main__":
    main()
