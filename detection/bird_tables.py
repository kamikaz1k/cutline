"""Regenerate the result tables from the selected configuration and audited local replays."""

from pathlib import Path

from .bird_data import BUDGETS, PILOT, WEIGHTS, read
from .bird_replay import BASE
from .earlybird_corpus import TARGET, digest

B = [str(k) for k in BUDGETS]
SERIAL = PILOT / "serial"


def fmt(x, n):
    return f"{x:,} ({100 * x / n:.1f}%)"


def table(cols, rows):
    def row(x):
        return "| " + " | ".join(str(s) for s in x) + " |"

    return "\n".join([row(cols), row(["---"] * len(cols)), *[row(r) for r in rows]])


def counts(m):
    n = m["targets"]
    return [fmt(m[k], n) for k in ("full", "accepted")] + [f"{m['audibleMS'] / 1000:.2f} s"]


def stream_exposure(paced):
    """Recreate the adaptive player from the measured clock, then union every edit."""
    import math
    from collections import Counter

    import numpy as np

    from .bird_end import endpoint, exposure, merged, reach
    from .bird_presets import replay

    ref = read(BASE / "test-reference.json")
    assert ref["pcmSha256"] == paced["pcm"]
    words = [w for clip in ref["clips"] for w in clip["events"]]
    with np.load(SERIAL / "paced.npz", allow_pickle=False) as archive:
        scores, costs = archive["signals"], archive["cost"]
    cfg = read(SERIAL / "detector.json")

    def tally(cuts):
        counts = Counter()
        for w in words:
            counts.update(exposure(w["a"], w["b"], w.get("first", w["a"]), cuts))
        counts["n"] = len(words)
        return counts

    results = {}
    for ms in BUDGETS:
        result = {}
        for key, method in [("early", "detector"), ("nemo", "reference")]:
            player = paced["budgets"][str(ms)][method]["player"]
            stat = tally(player["cuts"])
            assert (
                stat["playAllowed"] == player["tailCovered"]
                and stat["playOpen"] == player["missed"]
            )
            assert stat["playFull"] == player["full"]
            result[key] = stat
        name = f"delay{ms}_f20"
        profile = cfg["profiles"][name]
        trace = replay(scores, costs, profile)
        spans = []
        for _, tick in trace["signals"]:
            wait = math.ceil(trace["costs"][tick])
            stop = endpoint(tick, ms, wait, trace["trace"][tick], profile["extension"])
            spans.append((reach(tick, ms, wait), min(math.ceil(ref["samples"] / 16), stop)))
        cuts = merged(spans)
        alternative = tally(cuts)
        check = paced["profiles"][name][str(ms)]["adaptive"]
        assert alternative["playAllowed"] >= check["accepted"]
        assert alternative["playFull"] >= check["full"]
        assert (
            sum(b - a for a, b in cuts)
            - sum(w["b"] - w["a"] for w in words)
            + alternative["playAudibleMS"]
            == check["outsideTargetMS"]
        )
        result["adaptive"] = alternative
        results[str(ms)] = result
    return results


def listener_table(stats):
    rows = []
    for ms in B:
        for k, name in [
            ("early", "Earlybird"),
            ("adaptive", "Earlybird adaptive"),
            ("nemo", "Nemotron"),
        ]:
            x = stats[ms][k]
            rows.append(
                [
                    ms,
                    name,
                    x["playFull"],
                    x["playAllowed"] - x["playFull"],
                    x["n"] - x["playAllowed"] - x["playOpen"],
                    x["playOpen"],
                    f"{x['playAudibleMS'] / 1000:.2f}",
                    f"{x['playBeyondMS'] / 1000:.2f}",
                ]
            )
    return [
        "### What remains audible in playback",
        table(
            [
                "Delay, ms",
                "Method",
                "Fully hidden",
                "Opening only",
                "Partial leak",
                "Fully audible",
                "Exposed, s",
                "Past first, s",
            ],
            rows,
        ),
        "The four word counts are mutually exclusive. This playback check unions every cut, so an accidental overlap can hide a word even when the detector failed to identify it. Exposed counts all remaining target audio. Past first excludes the allowed initial phoneme. Adaptive uses the delay-specific f20 setting and conditional extensions. The main comparison above still requires the first correct alert.",
    ]


def paced_curve(paced, nemo):
    import runpy

    from .bird_score import playback_curve

    scorer = runpy.run_path("podcasts/Scripts/score-earlybird.py")["score"]
    reference = read(BASE / "test-reference.json")
    traces = {"early": paced["alerts"], "nemo": nemo["alerts"]}
    details = {
        key: {ms: scorer(reference, events, ms)[1] for ms in BUDGETS}
        for key, events in traces.items()
    }
    curve = playback_curve(details)
    for key, series in curve.items():
        for ms, record in series.items():
            check = scorer(reference, traces[key], ms)[0]["matching"]
            assert all(value == check[metric] for metric, value in record.items())
    return curve


def delay_table(main, paced, nemo):
    stream = paced_curve(paced, nemo)
    rows = []
    for ms in range(50, 501, 25):
        data = [main["curve"][name][str(ms)] for name in ["early", "nemo"]]
        data.extend(stream[name][ms] for name in ["early", "nemo"])
        rows.append([ms, *[r["accepted"] for r in data], *[r["full"] for r in data]])
    return [
        "## How much playback delay buys the same coverage?",
        "This post-lock diagnostic replays the actual alert times at 25 ms intervals. Each device clock, detection rule, class, edit end and false-alert count stays fixed. Extra lead can rescue late starts. It cannot recover a word without an alert or cover an ending that the fixed hold misses. Equal pass counts can correspond to different words and different amounts of audible speech.",
        table(
            [
                "Delay",
                "E clips",
                "N clips",
                "E stream",
                "N stream",
                "Strict E clips",
                "Strict N clips",
                "Strict E stream",
                "Strict N stream",
            ],
            rows,
        ),
        "Delay is in ms. E means Earlybird and N means Nemotron. The clips contain 938 targets and the continuous stream 116. The first four result columns allow the first sound. Changes within a few tens of milliseconds can reflect automated alignment and playback block rounding. Intermediate delays describe estimated coverage from traces. They are not new deployment profiles.",
    ]


def recovery_tables():
    names = {
        "early": "Tuned",
        "nemo": "Nemotron",
        "stock": "Stock",
        "early+nemo": "Tuned + Nemotron",
        "early+stock": "Tuned + stock",
    }
    output = [
        "## Can another recognizer cover the remaining words?",
        "Exploratory playback only. Combine all saved mutes without knowing which words the other system missed. Each system keeps its own recorded schedule. Running both at once could cost more time and memory. No speedup or joint deployment is implied.",
    ]
    for size in (3240, 10610):
        root = SERIAL / f"prefix-{size}"
        raw = read(root / "recovery.json")
        metrics = read(root / "report.json")
        assert raw["n"] == size and raw["order"] == metrics["order"]
        hours = metrics["falseRateDifferences"]["ordinary"]["hours"]
        rows = []
        for ms in ("250", "500"):
            for key, entry in raw["outcomes"][ms].items():
                rows.append(
                    [
                        ms,
                        names[key],
                        entry["playAllowed"],
                        entry["playOpen"],
                        f"{entry['playBeyondMS'] / 1000:.2f}",
                        entry["saved"] if "+" in key else "—",
                        entry["partly"] if "+" in key else "—",
                        entry["ordinaryCuts"],
                        f"{entry['ordinaryMS'] / 1000:.2f}",
                        f"{entry['confusableMS'] / 1000:.2f}",
                    ]
                )
        output += [
            f"### {size:,} clips · {raw['outcomes']['250']['early']['n']} words · {hours:.2f} ordinary hours",
            table(
                [
                    "Delay",
                    "Player",
                    "Allowed",
                    "Fully audible",
                    "Past first, s",
                    "Saved",
                    "Partial",
                    "Clean cuts",
                    "Clean, s",
                    "Similar, s",
                ],
                rows,
            ),
        ]
    output += [
        "Allowed includes a fully hidden word or just the first sound audible after combining all cuts. A neighboring mute can therefore count here. Saved and Partial track only words that the tuned detector left completely audible. Saved means the combination now covers at least the portion after the first sound. Partial means it removes some audio but still leaks part of the word. Clean cuts count separate interruptions after merging touching edits. The stock decoder is available on the smaller subset only."
    ]
    stats = read(SERIAL / "prefix-10610/recovery.json")["paired"]
    rows = []
    for ms in B:
        x = stats[ms]
        row = [ms]
        for k in ("openPoints", "pastFirstMS", "audibleMS"):
            lo, hi = x[k]["paired95"]
            row += [f"{x[k]['delta']:+.2f}", f"{lo:+.2f} to {hi:+.2f}"]
        rows.append(row)
    output += [
        "### Paired playback differences across 938 words",
        table(
            [
                "Delay",
                "Fully audible, points",
                "95% interval",
                "Past first, ms",
                "95% interval",
                "All exposed, ms",
                "95% interval",
            ],
            rows,
        ),
        "Earlybird minus Nemotron using the two individual players with the primary rules. Positive numbers mean more audible speech from Earlybird. Time is the average per marked word, including zeros. The intervals use 5,000 paired draws of the 107 recordings, keeping all of each recording’s words together. A shorter total leak can coexist with more fully audible words or more leaked speech past the opening sound.",
    ]
    return output


def group_tables():
    data = read(SERIAL / "prefix-10610/groups.json")
    rows = []
    for ms in B:
        check = data["budgets"][ms]
        interval = check["paired95"]
        assert check["groups"] == 34 and check["largest"] == [250, 193, 130]
        row = [ms]
        for k in ("acceptedPoints", "openPoints", "pastMS"):
            a, b = interval[k]
            row.append(f"{a:+.1f} to {b:+.1f}")
        for k in ("early", "nemo"):
            row.append(f"{check['equalGroupPct'][k]:.1f}%")
        drop = check["omitTopThree"]
        row += [fmt(drop[k + "Accepted"], drop["n"]) for k in ("early", "nemo")]
        rows.append(row)
    return [
        "## Sensitivity to related recordings",
        table(
            [
                "Delay",
                "Covered, pp",
                "Fully audible, pp",
                "Past first, ms",
                "Mean E",
                "Mean N",
                "Omit three E",
                "Omit three N",
            ],
            rows,
        ),
        "The first three result columns are paired 95% intervals for Earlybird minus Nemotron. They resample the 34 linked groups of recordings with timed targets 5,000 times. Coverage allows the first sound. The next two columns count each group equally. The last two omit all 573 words belonging to the largest three groups. E means Earlybird and N means Nemotron.",
        "Group links come from the existing [split audit](PODCAST_SPLIT_AUDIT.md). They are evidence of related recordings and cannot prove every speaker is distinct. These checks are exploratory and reuse the same speech.",
    ]


def candidate_tables():
    from .bird_candidates import EXTRA

    data = read(PILOT / "candidate-opportunities-dev.json")
    assert data["config"] == digest(WEIGHTS / "detector.json")
    assert data["split"] == "dev" and data["costMS"] == 8
    opportunity, policy = [], []

    def gate(name, record):
        policy.append(
            [
                name,
                record["ordinary"],
                record["confusable"],
                *[
                    f"{values['accepted']} / {values['playOpen']}"
                    for values in (record["playback"][ms] for ms in B)
                ],
            ]
        )

    gate("Nemotron", data["reference"])
    gate("Earlybird", data["primary"])
    for item in data["results"]:
        rate = item["rate"]
        if rate:
            gate(f"Lower to {rate}/h", item["lowerGate"])
        for ms in B:
            counts = item["ceiling"][ms]
            opportunity.append(
                [
                    f"{rate}/h" if rate else "All",
                    ms,
                    item["ordinaryProposals"],
                    item["similarProposals"],
                    counts["n"],
                    counts["touch"],
                    counts["strict"],
                    counts["possible"],
                    *[counts[f"plus{e}"] for e in EXTRA],
                ]
            )
    return [
        "## Can weak predictions help recover misses?",
        "Development only, 764 targets. The fixed Earlybird decision runs every 80 ms. A second classifier could review weaker ticks that the primary rule skipped. The proposed workload is a limit on additional predictions per ordinary hour, before any verifier or cooldown between proposals. Only the best class per update is eligible. A previous primary alert of that class blocks review for 720 ms.",
        table(
            [
                "Reviews",
                "Delay, ms",
                "Ordinary",
                "Similar",
                "Untouched",
                "Can touch",
                "Strict",
                "Allowed",
                *[f"+{e} ms" for e in EXTRA],
            ],
            opportunity,
        ),
        "Ordinary and Similar count eligible ticks on clean controls. The remaining columns count previously untouched words. Can touch means a same-class proposal could mute any portion. Strict and Allowed require coverage to the end. The last columns charge extra verification time on top of 8 ms and allow the first sound. The 20 ms edit grid creates ties. These are separate per-word ceilings using the answer key. They assume perfect selection, no queuing between proposals, no conflicts with other words and no new false alarms. No verifier has been fitted.",
        "### What happens if every weaker prediction is eligible to mute?",
        table(["Gate", "Ordinary", "Similar", "100", "250", "500"], policy),
        "The first two numeric columns count false alerts after applying the class cooldown. Each timing cell shows first-sound passes / completely audible words out of 764. Lower settings replace the single threshold, keeping the same model and 240 ms hold. An earlier warning can expire before the end or suppress another alert, so the lower gate can reduce coverage.",
    ]


def transfer_tables():
    from .bird_transfer import OUT, SETS

    names = {
        "interviews": "DC interviews",
        "cv-adapt": "Read speech",
        "calls": "Complete calls",
        "libri": "Clean narration",
    }
    rows, playback, groups = [], [], []
    for key in SETS:
        record = read(OUT / key / "report.json")
        assert record["meta"]["config"] == digest(WEIGHTS / "detector.json") and record["cost"] == 8
        n = record["targets"]
        a, b = (record[k]["detail250"] for k in ("early", "nemo"))
        assert a["words"].keys() == b["words"].keys()
        subsets = [(word, counts, b["words"][word]) for word, counts in a["words"].items()]
        if "withoutLargest" in a:
            subsets.append(
                ("Excluding largest interview", a["withoutLargest"], b["withoutLargest"])
            )
        for label, u, v in subsets:
            assert u["n"] == v["n"]
            groups.append(
                [
                    names[key],
                    label,
                    u["n"],
                    *[f"{u[m]} / {v[m]}" for m in ("matched", "accepted", "open")],
                ]
            )
        for method, label in [("early", "Earlybird"), ("nemo", "Nemotron")]:
            x = record[method]
            if n:
                for ms in ("250", "500"):
                    scores = x["scores"][ms]
                    assert (
                        0 <= scores["playFull"] <= scores["playAllowed"] <= n - scores["playOpen"]
                    )
                    playback.append(
                        [
                            names[key],
                            label,
                            ms,
                            scores["playFull"],
                            scores["playAllowed"] - scores["playFull"],
                            n - scores["playAllowed"] - scores["playOpen"],
                            scores["playOpen"],
                            f"{scores['playBeyondMS'] / 1000:.2f}",
                            f"{scores['ordinary'] / (1000 * record['hours']):.2f}",
                        ]
                    )
            rows.append(
                [
                    names[key],
                    label,
                    n,
                    record["phones"].get("usable", 0),
                    x["matches"],
                    *[
                        f"{x['scores'][ms]['full']} / {x['scores'][ms]['accepted']}" if n else "—"
                        for ms in B
                    ],
                    f"{record['hours']:.2f}",
                    x["clean"],
                    f"{x['fp']:.2f}",
                ]
            )
    return [
        "## Transfer beyond the podcast clips",
        table(
            [
                "Speech",
                "Model",
                "Words",
                "Aligned",
                "Matched",
                "100",
                "250",
                "500",
                "Clean h",
                "Errors",
                "Errors/h",
            ],
            rows,
        ),
        "Each timing cell gives strict passes / first sound allowed. A missing transition requires strict coverage. The same primary gate, 240 ms hold and 8 ms fixed charge apply throughout. This exploratory check uses batched causal Earlybird speech features and the saved Nemotron alerts. The 80 ms decision clock and cooldown run continuously through each call. Processing speed is outside the comparison.",
        "### What would play on these recordings?",
        table(
            [
                "Speech",
                "Model",
                "Delay, ms",
                "Fully muted",
                "Opening only",
                "Partial",
                "Entirely audible",
                "Past opening, s",
                "Clean s/h",
            ],
            playback,
        ),
        "The four word counts include all overlapping edits. Past opening sums target speech that gets through after the first sound. Clean s/h counts seconds removed per hour on separate clean files.",
        "### Word mix at 250 ms",
        table(
            ["Speech", "Subset", "Words", "Matched", "First sound allowed", "Entirely audible"],
            groups,
        ),
        "Each pair gives Earlybird / Nemotron counts. Matched includes later alerts. The interview sensitivity row covers all words from the four other recordings and overlaps the word rows.",
        "These four [earlier evaluation sets](DETECTION_RESULTS.md#transfer-beyond-the-podcast-sample) differ in vocabulary, number of speakers and timing quality. One interview accounts for 109 of 172 targets. The read speech repeats prompts and contains only three sound classes. The calls contain 16 targets and the narration tests false alarms only. Do not pool these counts with one another or with podcasts.",
    ]


def opportunity_tables():
    small = read(SERIAL / "prefix-3240/opportunity.json")
    full = read(SERIAL / "prefix-10610/opportunity.json")
    assert full["order"] == small["order"]
    rows = []
    for ms, item in full["evidence"].items():
        n = item["aligned"]
        rows.append(
            [ms, n, item["none"], item["atLeast20"], item["atLeast40"], f"{item['p50']:.0f}"]
        )
    results = [
        "## How much speech could the model hear by the deadline?",
        table(
            [
                "Delay, ms",
                "Aligned",
                "None after first",
                "At least 20 ms",
                "At least 40 ms",
                "Median, ms",
            ],
            rows,
        ),
        "For each aligned word, use the last 80 ms update that could still start a cut by the end of the first sound. Charge the recorded Earlybird processing time, queue, guard and block rounding. Count the target audio between that first transition and the cutoff, stopping at the word end. The median includes zeros. This describes the input available even if the detector stayed silent. An initial sound can itself provide useful evidence.",
    ]
    rows = []
    for ms, group in small["planning"].items():
        for k, name in (("common", "Common"), ("adaptive", "Adaptive")):
            item = group[k]
            rows.append(
                [
                    ms,
                    name,
                    item["old"],
                    item["retained"],
                    item["lost"],
                    f"{item['predictedWins']} / {item['possible']}",
                    item["otherWins"],
                    item["new"],
                ]
            )
    return results + [
        "### Did we recover the words in the original estimate?",
        table(
            [
                "Delay",
                "Tuned version",
                "Stock",
                "Kept",
                "Lost",
                "Forecast wins",
                "Other wins",
                "Total",
            ],
            rows,
        ),
        "On the original 385-word subset, the [estimate](EARLYBIRD_PILOT.md) identified stock misses a hypothetical alert one update earlier could catch with later confirmation. Forecast wins counts actual successes among those candidates. Other wins were outside that group. The total equals kept plus both kinds of win. The models run independently. A recovered word can reflect recognition, processing speed, the decision rule or mute duration.",
    ]


def training_summary():
    from itertools import combinations

    from .bird_choose import experiment
    from .bird_data import ROOT, manifest

    summary = read(ROOT / "sample.json")
    groups = {k: manifest(k) for k in ("train", "dev", "test")}
    for a, b in combinations(groups.values(), 2):
        for field in ("id", "recording", "sha256", "speaker"):
            assert {r[field] for r in a}.isdisjoint(r[field] for r in b)
    rows = []
    for key, group in groups.items():
        rows.append(
            [
                key,
                f"{len(group):,}",
                len({r["recording"] for r in group}),
                len({r["speaker"] for r in group}),
                f"{sum(r['samples'] for r in group) / 57600000:.2f}",
                f"{sum(len(r['times']) for r in group):,}",
                f"{sum(r['samples'] for r in group if r['kind'] == 'ordinary') / 57600000:.2f}",
                f"{sum(r['samples'] for r in group if r['kind'] == 'confusable') / 57600000:.2f}",
            ]
        )
    out = [
        "## Speech splits and local training",
        table(
            [
                "Split",
                "Clips",
                "Recordings",
                "Speaker groups",
                "Hours",
                "Timed words",
                "Ordinary h",
                "Similar h",
            ],
            rows,
        ),
        "No shared clip IDs, recording IDs, speaker groups or exact audio hashes across the three manifests. Speaker groups come from existing metadata. These checks cannot rule out repeated hosts under different IDs. Only timed words contribute to the coverage counts.",
    ]
    rows = []
    for run in range(1, 6):
        folder, meta = experiment(run)
        settings = read(folder / "settings.json")
        for key in ("train", "dev"):
            assert settings[key]["manifest"] == summary[key]["sha256"]
        hist = read(folder / "history.json")
        assert len(hist) == settings["config"]["epochs"]
        rows.append(
            [
                run,
                "PyTorch MPS" if run < 5 else "MLX",
                len(hist),
                meta["best"]["epoch"],
                *[f"{sum(x[k] for x in hist) / 60:.1f}" for k in ("train", "dev", "seconds")],
            ]
        )
    out += [
        table(["Run", "Engine", "Epochs", "Chosen epoch", "Fit min", "Dev min", "Total min"], rows),
        "The first four rows are independent classifier fits. Run 5 starts from run 4 and also adjusts two speech layers. Times are sums of the saved epoch logs. They include the pacing used to reduce load on the Mac. Feature preparation, broader calibration and final replays are separate.",
    ]
    return out


def stock_subset():
    """Rebuild the earlier recognizer's events at common cost from its 108 saved shards."""
    import numpy as np

    from .bird_data import manifest
    from .earlybird_metrics import targets
    from .earlybird_snapshot import collect
    from .phone_alignment import anchors
    from .tokens import steps

    rows = manifest("test")
    marks = anchors(rows)
    lookup = {r["id"]: r for r in rows}
    selected = rows[:3240]
    events, times = collect(TARGET, ["earlybird"], {r["id"] for r in selected}, lookup)
    report = read(TARGET / "prefix-3240/report.json")
    counts = {}
    for ms in BUDGETS:

        def accepted(cost, ms=ms):
            return sum(
                x["accepted"]
                for x in targets(selected, marks, events["earlybird"], times, ms, fixed=cost)
            )

        gold = report["budgets"][str(ms)]["methods"]["earlybird"]
        assert accepted(None) == gold["matching"]["accepted"]
        assert accepted(20) == gold["sensitivity"]["20"]["accepted"]
        counts[ms] = accepted(8)
    service = np.concatenate(
        [np.load(TARGET / f"live-{i:05d}.npy", allow_pickle=False) for i in range(0, 3240, 30)]
    )
    assert len(service) == sum(steps(r["samples"]) for r in selected)
    return {
        "p50": float(np.median(service)),
        "mean": float(service.mean()),
        "p95": float(np.percentile(service, 95)),
    }, counts


def phase_tables():
    diagnostic = read(PILOT / "phase-diagnostic.json")
    assert diagnostic["config"] == digest(WEIGHTS / "detector.json")
    rows = []
    summary = []
    for study, title in [("development", "Development"), ("continuous", "Continuous")]:
        phases = diagnostic[study]["phases"]
        for first, r in phases.items():
            control = (
                f"{r['ordinary']} / {r['confusable']}"
                if study == "development"
                else f"{r['controlMS'] / 1000:.2f} s"
            )
            rows.append(
                [
                    title,
                    first,
                    r["100"],
                    r["specific100"],
                    r["strict250"],
                    r["250"],
                    r["500"],
                    control,
                ]
            )
        for delay in B:
            data = diagnostic[study]["stability"][delay]
            assert data["all"] + data["none"] + data["changing"] == data["targets"]
            summary.append(
                [title, delay, data["targets"], data["all"], data["changing"], data["none"]]
            )
    return [
        "## How much does the update clock matter?",
        "This exploratory check resamples the saved 20 ms detector scores at four possible starts for an 80 ms clock. The temporal layers use the same 80 and 160 ms history spacing. Smoothing and cooldown start over for each sampled stream. The regular 80 ms rule stays fixed, with 8 ms processing time and a fixed 240 ms hold. The specific 100 column alone uses the separate 100 ms rule.",
        table(
            ["Speech", "First tick", "100", "Specific 100", "Strict 250", "250", "500", "Controls"],
            rows,
        ),
        "Times are in ms. Controls show ordinary / similar alert counts for development and total muted control seconds on the continuous stream, using the common rule. The 20 ms first tick replicated every primary alert on the continuous stream. On development the denser computation changes some decisions near threshold, so the first row is a cross-check rather than an exact reproduction.",
        table(["Speech", "Delay, ms", "Targets", "All four", "Some", "None"], summary),
        "Each word is counted once. The last three columns count words with a successful first-sound edit at every clock offset, some offsets or no offsets. Repeated phases of a word are dependent. This check varies when the detector can decide. The earlier timing sensitivity varies where the first sound ends.",
    ]


def evidence(include_transfer=True):
    cfg = read(WEIGHTS / "detector.json")
    assert cfg == read(SERIAL / "detector.json") and digest(WEIGHTS / cfg["head"]) == cfg["sha256"]
    assert digest(WEIGHTS / cfg["encoder_file"]) == cfg["encoder_sha256"]
    folder = PILOT / f"run-{cfg['run']:02d}"
    main = read(SERIAL / "prefix-10610/report.json")
    short = read(SERIAL / "prefix-3240/report.json")
    prev = read(TARGET / "prefix-3240/report.json")
    paced = read(SERIAL / "paced.json")
    stock = read(BASE.parent / "earlybird/test-earlybird.report.json")
    nemotron = read(BASE / "test-nemotron.json")
    assert short["order"] == prev["order"] == main["order"]
    assert paced["pcm"] == stock["pcmSha256"] == nemotron["pcmSha256"]
    out = [
        "# Earlybird local pilot · measurements",
        "All results are from the Mac. Each target needs its own matching alert. Strict coverage hides the entire word. First allowed includes strict successes and also allows just the opening sound. Both require hiding the end. Exposed time sums all target audio left audible by the first matching edit, including any permitted opening sounds. A missing first boundary requires strict coverage.",
        "The three cohorts below overlap. Do not add their counts. The main results use one frozen gate and a fixed 240 ms forward mute. Each decision pays its measured timing, a 20 ms playback guard and rounding to 20 ms output blocks.",
    ]
    out += ["## All 10,610 isolated clips · 938 timed targets"]
    methods = {"early": "Earlybird detector", "nemo": "Nemotron"}
    rows = []
    for delay in B:
        for key, name in methods.items():
            x = main["budgets"][delay][key]
            rows.append(
                [
                    delay + " ms",
                    name,
                    *counts(x["matching"]),
                    f"{x['controls']['ordinary']['secondsRemoved']:.2f} s",
                    f"{x['controls']['confusable']['secondsRemoved']:.2f} s",
                ]
            )
    out += [
        table(
            [
                "Delay",
                "Method",
                "Strict",
                "First allowed",
                "Exposed",
                "Ordinary muted",
                "Similar muted",
            ],
            rows,
        )
    ]
    rows = []
    for delay in B:
        data = main["budgets"][delay]["paired"]["accepted"]
        lo, hi = data["paired95Points"]
        rows.append(
            [
                delay + " ms",
                *[data[k] for k in ("both", "onlyEarlybird", "onlyNemotron", "neither")],
                f"{data['gapPoints']:+.2f}",
                f"{lo:+.2f} to {hi:+.2f}",
            ]
        )
    out += [
        "### Paired difference in first-allowed coverage",
        table(
            [
                "Delay",
                "Both",
                "Only Earlybird",
                "Only Nemotron",
                "Neither",
                "Gap, points",
                "95% interval",
            ],
            rows,
        ),
        f"Earlybird minus Nemotron in percentage points. The intervals resample {data['recordings']} recordings with replacement 5,000 times, retaining the two methods’ results together for each word. The intervals describe this sample. They do not account for all prior experiments or alignment errors.",
    ]
    rows = []
    for key, name in methods.items():
        s = main["timing"][key]
        m = main["budgets"]["250"][key]["matching"]
        rows.append(
            [
                name,
                f"{s['p50']:.2f}",
                f"{s['p95']:.2f}",
                f"{s['p99']:.2f}",
                s["over80"],
                f"{s['sourceSpeed']:.1f}×",
                f"{m['readyMS']['p50']:.1f}",
                f"{m['readyMS']['p95']:.1f}",
                m["matched"],
            ]
        )
    out += [
        "### Processing cost and time to alert",
        table(
            [
                "Method",
                "Step p50",
                "p95",
                "p99",
                "Over 80 ms",
                "Throughput",
                "Alert p50",
                "p95",
                "Matches",
            ],
            rows,
        ),
        "All times in ms. A step processes 80 ms of new input after an initial 20 ms prefix. Throughput divides actual audio duration by total detector time, charging the extra silence at clip ends. It excludes file reads, model loading and the audio device. Alert time includes the speech needed to recognize a matched word, processing and any queue. Unrecognized words are excluded from alert percentiles.",
    ]
    shared = main["budgets"]["250"]["paired"]["common"]
    delta = shared["readyMS"]["earlybirdMinusNemotron"]["p50"]
    out += [
        f"Across the {shared['targets']} words matched by both, the median paired difference in alert time was {delta:+.1f} ms for Earlybird minus Nemotron."
    ]
    rows = []
    for key, name in methods.items():
        stats = main["timing"][key]["prefetch"]
        lag = stats["settings"]["prefill"]
        rows.append(
            [
                name,
                *[f"{stats['first_500_ms'][q]:.2f}" for q in ("50", "95", "99")],
                f"{stats['under100']:,}",
                lag["affected_after_start"],
                f"{lag['worst_shortfall_ms']:.1f}",
            ]
        )
    out += [
        "### Prerecorded audio on a warm Mac",
        table(
            ["Method", "Prefill p50", "p95", "p99", "Under 100 ms", "Late clips", "Worst gap"], rows
        ),
        "The detector first scans 500 ms of already decoded audio. Playback then starts and the detector can read up to one second ahead. Late clips missed at least one subsequent processing deadline. Times are in ms. This is a scheduling simulation using measured steps. These startup times exclude data transfer and audio decoding and cannot be used for live input.",
    ]
    rows = []
    for key in ["ordinary", "confusable"]:
        x = main["falseRateDifferences"][key]
        a, b = x["alerts"]
        h = x["hours"]
        lo, hi = x["paired95"]
        rows.append(
            [key, f"{h:.2f}", a, b, f"{a / h:.2f}", f"{b / h:.2f}", f"{lo:+.2f} to {hi:+.2f}"]
        )
    out += [
        "### False alerts on controls",
        table(
            ["Speech", "Hours", "Earlybird", "Nemotron", "Earlybird/h", "Nemotron/h", "95% gap/h"],
            rows,
        ),
        "Thresholds were fixed on development speech. Equal development budgets need not yield equal test rates. A paired bootstrap resamples recordings within each control set.",
    ]
    rows = []
    for delay in B:
        for key, name in methods.items():
            m = main["budgets"][delay][key]["matching"]
            data = main["budgets"][delay][key]["sensitivity"]
            rows.append(
                [
                    delay,
                    name,
                    m["minus40"],
                    m["accepted"],
                    m["plus40"],
                    data["0"]["accepted"],
                    data["8"]["accepted"],
                    data["20"]["accepted"],
                ]
            )
    out += [
        "### Timing sensitivity",
        table(
            [
                "Delay, ms",
                "Method",
                "First −40 ms",
                "Estimated",
                "First +40 ms",
                "Cost 0 ms",
                "Cost 8 ms",
                "Cost 20 ms",
            ],
            rows,
        ),
        "The first three counts move only the estimated first-phoneme transition, retaining the measured compute clock. The last three keep the transition unchanged and substitute the same fixed processing time per decision. No signals are regenerated.",
    ]
    rows = []
    for ms in B:
        for key, name in methods.items():
            item = main["budgets"][ms][key]
            matching = item["matching"]
            agreed = matching["agreed"]
            f = matching["initialF"]
            other = matching["targets"] - f["targets"]
            rows.append(
                [
                    ms,
                    name,
                    agreed["targets"],
                    agreed["accepted"],
                    item["context"]["accepted"],
                    fmt(f["accepted"], f["targets"]),
                    fmt(matching["accepted"] - f["accepted"], other),
                ]
            )
    out += [
        "### Does the first sound estimate change the result?",
        table(
            [
                "Delay",
                "Method",
                "Agreeing words",
                "Word only",
                "Context",
                "Both F forms",
                "Other words",
            ],
            rows,
        ),
        "For the agreement check, the isolated and full-clip alignments must place both word endpoints within 80 ms and the phoneme transition within 40 ms, with both transitions inside the original word. Word only and Context use the same agreed words and alert, changing just the first-sound cutoff. Both alignment methods use PocketSphinx. The last two columns split the entire test by pronunciation, using the original cutoff. These are timing proxies, not human judgments of recognizability.",
    ]
    rows = []
    for key, name in methods.items():
        for delay in B:
            x = main["budgets"][delay][key]["matching"]["outcomes"]
            rows.append(
                [
                    delay,
                    name,
                    *[
                        x.get(k, 0)
                        for k in [
                            "no_match",
                            "late",
                            "short",
                            "late_and_short",
                            "strict",
                            "first_only",
                        ]
                    ],
                ]
            )
    out += [
        "### Where the first edit failed or succeeded",
        table(
            [
                "Delay, ms",
                "Method",
                "No match",
                "Late",
                "Short",
                "Both failures",
                "Strict",
                "First only",
            ],
            rows,
        ),
    ]
    rows = []
    for word, entry in main["budgets"]["250"]["early"]["matching"]["byWord"].items():
        cells = [word, entry["targets"]]
        for delay in B:
            for key in methods:
                cells.append(main["budgets"][delay][key]["matching"]["byWord"][word]["accepted"])
        rows.append(cells)
    out += [
        "### First-allowed counts by word",
        table(["Word", "Targets", "E 100", "N 100", "E 250", "N 250", "E 500", "N 500"], rows),
        "E is Earlybird and N is Nemotron. The two forms of the F-word use the same recognition class.",
    ]
    sections(out, main, short, prev, paced, stock, nemotron, folder)
    if include_transfer:
        out.extend(transfer_tables())
    out.extend(training_summary())
    out.extend(candidate_tables())
    out.append(
        "[Study summary](EARLYBIRD_LOCAL.md) · [Selection rules](EARLYBIRD_LOCAL_PROTOCOL.md) · [Reproduction](EARLYBIRD_LOCAL_REPLAY.md)"
    )
    Path("docs/EARLYBIRD_LOCAL_TABLES.md").write_text("\n\n".join(out) + "\n")


def same_cost(trial, nemotron, cost=8):
    """Replay reported events at the same fixed cost without revising any decisions."""
    import runpy

    player = runpy.run_path("podcasts/Scripts/score-earlybird.py")
    ref = read(BASE / "test-reference.json")
    assert trial["pcm"] == nemotron["pcmSha256"] == ref["pcmSha256"]
    results = []
    for ms in BUDGETS:
        record = [ms]
        for source in [trial, nemotron]:
            trace = [{**a, "ready": a["heard"] + cost} for a in source["alerts"]]
            x, _ = player["score"](ref, trace, ms)
            record.extend([x["matching"]["full"], x["matching"]["accepted"]])
        results.append(record)
    return results


def sections(out, main, short, prev, paced, stock, nemotron, folder):
    methods = {"early": "Earlybird", "nemo": "Nemotron"}
    rows = []
    for key, name in methods.items():
        for mode, d in main["endings"][key].items():
            x = d["250"]
            rows.append(
                [
                    name,
                    mode,
                    *[d[ms]["accepted"] for ms in B],
                    f"{x['ordinary'] / 1000:.2f}",
                    f"{x['confusable'] / 1000:.2f}",
                    f"{x['extra'] / 1000:.2f}",
                ]
            )
    out += [
        "### Mute duration alone",
        table(
            ["Method", "End", "100", "250", "500", "Ordinary, s", "Similar, s", "Extra, s"], rows
        ),
        "These counts reuse the same initial alerts. Fixed holds 240 ms and long holds 400 ms. Adaptive can extend a 240 ms hold using later same-class word activity only if the edit can still be joined. The three duration columns use 250 ms playback delay. Extra is time outside marked words in timed target clips, excluding the two control groups.",
    ]
    ordinary = main["falseRateDifferences"]["ordinary"]["hours"]
    rows = []
    for name, x in main["profiles"].items():
        ms = name.split("_")[0].replace("delay", "") if name != "guarded" else "250"
        a = x["alerts"]
        numbers = [x[k][ms]["accepted"] for k in ["fixed", "adaptive"]]
        rows.append(
            [
                name,
                ms,
                *numbers,
                f"{a['ordinary'] / ordinary:.2f}",
                a["confusable"],
                f"{x['adaptive'][ms]['missed'] / 1000:.2f}",
            ]
        )
    out += [
        "### Optional playback settings",
        table(
            [
                "Setting",
                "Delay, ms",
                "Fixed",
                "Adaptive",
                "Ordinary/h",
                "Similar errors",
                "Exposed, s",
            ],
            rows,
        ),
        "Each row uses the same detector and a separate decision threshold selected for its delay. The suffix f20 or f48 specifies the allowed count over 8.14 development hours. Guarded also caps similar errors at nine on development. These simulations reuse the measured service times of one live gate and do not imply simultaneous operation. Exposed seconds use adaptive edits.",
        *listener_table(
            {
                ms: {
                    "early": main["endings"]["early"]["fixed"][ms],
                    "nemo": main["endings"]["nemo"]["fixed"][ms],
                    "adaptive": main["profiles"][f"delay{ms}_f20"]["adaptive"][ms],
                }
                for ms in B
            }
        ),
    ]
    rows = []
    for delay in B:
        current = short["budgets"][delay]
        then = prev["budgets"][delay]["methods"]
        assert current["nemo"]["matching"]["accepted"] == then["nemotron"]["matching"]["accepted"]
        for name, item in [
            ("New detector", current["early"]),
            ("Stock Earlybird", then["earlybird"]),
            ("Nemotron", current["nemo"]),
        ]:
            rows.append(
                [
                    delay,
                    name,
                    *counts(item["matching"]),
                    item["detector"]["clean_alarms"],
                    item["detector"]["near_alarms"],
                ]
            )
    out += [
        "## Original 3,240-clip subset · 385 targets",
        table(
            [
                "Delay, ms",
                "Method",
                "Strict",
                "First allowed",
                "Exposed",
                "Ordinary errors",
                "Similar errors",
            ],
            rows,
        ),
        "These are the same first 3,240 isolated clips in the exact order of the original stock comparison. The stock recognizer has a decoder and a different runtime. The comparison combines architecture, training and implementation changes.",
    ]
    profiles = []
    for ms in B:
        point = short["profiles"][f"delay{ms}_f20"]
        alternative = point["adaptive"][ms]
        original = prev["budgets"][ms]["methods"]["earlybird"]["matching"]
        gain = alternative["accepted"] - original["accepted"]
        profiles.append(
            [
                ms,
                original["accepted"],
                point["fixed"][ms]["accepted"],
                alternative["accepted"],
                f"{100 * gain / alternative['n']:+.2f}",
                f"{alternative['missed'] / 1000:.2f}",
                point["alerts"]["ordinary"],
                point["alerts"]["confusable"],
            ]
        )
    out += [
        "### Comparing the alternative to the original pilot estimate",
        table(
            [
                "Delay, ms",
                "Stock",
                "Specific",
                "Extended",
                "Gap, points",
                "Exposed, s",
                "Ordinary",
                "Similar",
            ],
            profiles,
        ),
        "All counts allow the first sound. Specific and Extended use the separate f20 rule for each delay, before and after conditional extensions. The gap and exposure describe the extended setting relative to stock coverage and its own audible target seconds. The final two columns count false alerts for that delay-specific rule.",
    ]
    timing, standard = stock_subset()
    rows = []
    for name, key in [
        ("New detector", "early"),
        ("Stock Earlybird", "stock"),
        ("Nemotron", "nemo"),
    ]:
        svc = timing if key == "stock" else short["timing"][key]
        counts8 = [
            standard[int(ms)]
            if key == "stock"
            else short["budgets"][ms][key]["sensitivity"]["8"]["accepted"]
            for ms in B
        ]
        total = short["timing"]["early"]
        speed = total["sourceMS"] / (svc["mean"] * total["updates"])
        rows.append([name, f"{svc['p50']:.2f}", f"{svc['p95']:.2f}", f"{speed:.1f}×", *counts8])
    out += [
        table(
            [
                "Method",
                "Step p50, ms",
                "Step p95, ms",
                "Speed",
                "Equal 100",
                "Equal 250",
                "Equal 500",
            ],
            rows,
        ),
        "Speed uses recorded inference time. The equal columns allow an artificial 8 ms per step for all three detectors, holding each one's original alerts fixed. This helps distinguish faster processing from decisions made on less speech. All three counts allow the first sound.",
    ]
    rows = []
    for delay in B:
        x = paced["budgets"][delay]
        earlier = stock["budgets"][delay]["methods"]
        assert x["reference"]["matching"]["accepted"] == earlier["nemotron"]["matching"]["accepted"]
        for name, r in [
            ("New detector", x["detector"]),
            ("Stock Earlybird", earlier["earlybird"]),
            ("Nemotron", x["reference"]),
        ]:
            player = r["player"]
            rows.append(
                [
                    delay,
                    name,
                    *counts(r["matching"]),
                    f"{player['controlMS'] / 1000:.2f} s",
                    f"{player['outsideTargetMS'] / 1000:.2f} s",
                ]
            )
    out += [
        "## Continuous 19-minute replay · 116 targets",
        table(
            [
                "Delay, ms",
                "Method",
                "Strict",
                "First allowed",
                "Exposed",
                "Controls muted",
                "Outside targets",
            ],
            rows,
        ),
        "The detectors share a PCM checksum. The continuous stream preserves history and has varied word phases. The controls here are short excerpts. Use the long isolated controls for hourly rates. Outside targets includes control audio and surrounding speech on positive clips.",
        f"The detector’s median and p99 processing times were {paced['speed']['p50']:.2f} and {paced['speed']['p99']:.2f} ms. The archived Nemotron times were {nemotron['computeP50MS']:.2f} and {nemotron['computeP99MS']:.2f} ms. The runs took place at different times and under different system loads. They are measurements of the Mac implementations.",
    ]
    rows = []
    for ms in B:
        x = paced["profiles"]["main"][ms]
        y = paced["profiles"][f"delay{ms}_f20"][ms]
        rows.append(
            [
                ms,
                x["fixed"]["accepted"],
                x["adaptive"]["accepted"],
                y["fixed"]["accepted"],
                y["adaptive"]["accepted"],
                f"{y['adaptive']['controlMS'] / 1000:.2f} s",
            ]
        )
    out += [
        table(
            [
                "Delay, ms",
                "Common",
                "Common extended",
                "Specific",
                "Specific extended",
                "Specific extended controls",
            ],
            rows,
        )
    ]
    out.extend(listener_table(stream_exposure(paced)))
    common = paced["budgets"]["250"]["paired"]["common"]
    heard = common["heardMS"]["earlybirdMinusNemotron"]["p50"]
    ready = common["readyMS"]["earlybirdMinusNemotron"]["p50"]
    out += [
        "### Separating recognition from compute time",
        f"On the {common['targets']} targets matched by both detectors, the median paired difference in audio consumed before an alert was {heard:+.1f} ms. The median paired difference including scheduling and processing was {ready:+.1f} ms. Both figures are Earlybird minus Nemotron. The medians do not necessarily add.",
        table(
            [
                "Delay, ms",
                "Earlybird strict",
                "Earlybird first allowed",
                "Nemotron strict",
                "Nemotron first allowed",
            ],
            same_cost(paced, nemotron),
        ),
        "This sensitivity substitutes 8 ms for every update and leaves every alert on its original input tick. It removes waiting and throughput differences. It does not change which words a model heard.",
    ]
    clock_rows = []
    for hop in [80, 40, 20]:
        serial = PILOT / ("serial" if hop == 80 else f"serial-{hop}")
        timed = read(serial / "continuous.json")
        assert timed["pcm"] == paced["pcm"]
        speed = timed["speed"]
        clock_rows.append(
            [
                hop,
                f"{speed['p50']:.2f}",
                f"{hop / speed['mean']:.1f}×",
                timed["profiles"]["main"]["matches"],
                *[timed["profiles"]["main"][ms]["fixed"]["accepted"] for ms in B],
                *[timed["profiles"][f"delay{ms}_f20"][ms]["adaptive"]["accepted"] for ms in B],
            ]
        )
    out += [
        "### Continuous replay at different update intervals",
        table(
            [
                "Step",
                "Cost",
                "Speed",
                "Matched",
                "100",
                "250",
                "500",
                "Alt 100",
                "Alt 250",
                "Alt 500",
            ],
            clock_rows,
        ),
        "One uninterrupted detector per row, using the same recording as the paced test above. The queue simulates the real arrival schedule with measured serial inference costs. Step is audio per update and cost is median processing per update, both in ms. The main columns use one common rule with a fixed hold. The Alt columns use separate delay-specific rules and conditional extensions. Thresholds were chosen on development for each clock.",
    ]
    reference = read(folder / "diagnostics.json")["reference"]
    rows = [
        [
            "Nemotron",
            "—",
            *[reference["scores"][ms]["accepted"] for ms in B],
            sum(reference["alerts"]["ordinary"].values()),
            sum(reference["alerts"]["confusable"].values()),
            f"{reference['scores']['250']['audibleMS'] / 1000:.2f}",
        ]
    ]
    for i, name in enumerate(
        ["Joint", "Later only", "Teacher", "Varied timing", "Two layers tuned"], 1
    ):
        trial = PILOT / f"run-{i:02d}"
        s = read(trial / "selected.json")["20"]["metrics"]
        epoch = read(trial / "best.json")["best"]["epoch"]
        rows.append(
            [
                f"{i} · {name}",
                epoch,
                *[s[m] for m in B],
                s["ordinary"],
                s["confusable"],
                f"{s['missedMS'] / 1000:.2f}",
            ]
        )
    out += [
        "## Development · 764 targets",
        table(["Run", "Epoch", "100", "250", "500", "Ordinary", "Similar", "Exposed, s"], rows),
        "The development comparison assumes 8 ms service time for every step. Coverage permits the first sound, uses a common rule per row and keeps the fixed 240 ms hold. Ordinary and similar columns count alerts. Exposure is at 250 ms. This is the selection set.",
    ]
    rows = []
    for hop in [80, 40, 20]:
        loc = folder if hop == 80 else folder / f"hop-{hop}"
        if not (loc / "selected.json").exists():
            continue
        m = read(loc / "selected.json")["20"]
        g = m["metrics"]
        ps = read(loc / "profiles.json")
        single = ps["delay100_f20" if hop == 80 else "100"]
        rows.append(
            [
                hop,
                *[g[ms] for ms in B],
                g["confusable"],
                m["cost20"]["250"],
                single["metrics"]["100"],
                single["adaptive"]["accepted"],
            ]
        )
    out += [
        "### Shorter input updates on development",
        table(
            [
                "Step, ms",
                "100",
                "250",
                "500",
                "Similar",
                "250 at 20 ms cost",
                "Specific 100",
                "Extended 100",
            ],
            rows,
        ),
        "The shorter intervals double or quadruple decisions per second. All use the original 80 and 160 ms temporal history spacing. The last two columns use a gate selected specifically for 100 ms, with the same 20 ordinary-alert budget. These are development results only.",
        *delay_table(main, paced, nemotron),
        *opportunity_tables(),
        *recovery_tables(),
        *phase_tables(),
        *group_tables(),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--podcasts-only", action="store_true", help="Omit transfer tests on other speech"
    )
    evidence(not parser.parse_args().podcasts_only)
