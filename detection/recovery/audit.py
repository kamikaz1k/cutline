"""Paired sensitivity checks on fixed outputs. This code has no model-fitting path."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .common import BUDGETS, OUT
from .evaluate import PRIMARY, RESULTS, SUMMARY, details, resample, same_words
from .observations import inputs
from .report import INPUTS, MODELS, ci, table

NOTES = Path("docs/EARLYBIRD_RECOVERY_AUDIT.md")


def contrast(rows, old, new):
    groups = defaultdict(lambda: np.zeros(5))
    for a, b in same_words({"words": old}, {"words": new}):
        rec = rows[a["clip"]]
        assert rec["group_known"] and rec["kind"] == "target"
        groups[rec["speaker"]] += [
            1,
            a["open"] - b["open"],
            b["accepted"] - a["accepted"],
            a["pastMS"] - b["pastMS"],
            b["matched"] - a["matched"],
        ]
    arr = np.asarray(sorted(groups.values(), key=lambda g: g[0], reverse=True))
    total = arr.sum(axis=0)
    if len(arr) < 4:
        raise ValueError("Need more than three linked groups")
    leave_one = total[None, :] - arr
    remainder = total - arr[:3].sum(axis=0)
    dist = resample(groups, ["open", "covered", "savedMS", "matched"], 142777)
    return {
        "totals": total.astype(int).tolist(),
        "groups": len(groups),
        "biggest": arr[:3, 0].astype(int).tolist(),
        "leaveOneLower": leave_one.min(axis=0).astype(int).tolist(),
        "leaveOneUpper": leave_one.max(axis=0).astype(int).tolist(),
        "rest": remainder.astype(int).tolist(),
        "win": (arr[:, 1:] > 0).sum(axis=0).tolist(),
        "loss": (arr[:, 1:] < 0).sum(axis=0).tolist(),
        "coveredPP": [100 * v for v in dist["covered"]],
        "fewerPP": [100 * v for v in dist["open"]],
    }


def report():
    source = read(SUMMARY)
    rows = inputs("test")
    assert len(rows) == source["clips"]
    probe_path = OUT / "probe/words.json"
    probes = read(probe_path)
    conditions = read(OUT / "probe/conditions.json")
    results = {"scores": digest(SUMMARY), "probes": digest(probe_path), "system": {}, "layer": {}}
    system = []
    layer = []
    for ms in BUDGETS:
        key = str(ms)
        new = details(PRIMARY, ms)["words"]
        for ref in ("adaptive", "nemotron", "direct-matched", "rebalance-matched"):
            old = details(ref, ms)["words"]
            r = contrast(rows, old, new)
            a = source["results"][key][ref]["stats"]
            b = source["results"][key][PRIMARY]["stats"]
            assert r["totals"][0:3] == [
                a["n"],
                a["open"] - b["open"],
                b["accepted"] - a["accepted"],
            ]
            results["system"][key + "_" + ref] = r

            def span(j, r=r):
                return f"{r['leaveOneLower'][j]:+} to {r['leaveOneUpper'][j]:+}"

            system.append(
                [
                    ms,
                    MODELS[ref],
                    r["totals"][1],
                    span(1),
                    f"{r['win'][0]} / {r['loss'][0]}",
                    r["totals"][2],
                    span(2),
                    f"{r['win'][1]} / {r['loss'][1]}",
                    f"{r['rest'][1]:+} / {r['rest'][2]:+}",
                ]
            )
        for first, last in (
            ("final", "middle"),
            ("middle", "both"),
            ("both", "cross"),
            ("both", "sound"),
            ("cross", "combined"),
        ):
            old, new = (probes[k][key] for k in [first, last])
            r = contrast(rows, old, new)
            a, b = (conditions[k][key] for k in [first, last])
            assert r["totals"][0:3] == [
                a["n"],
                a["open"] - b["open"],
                b["accepted"] - a["accepted"],
            ]
            results["layer"][key + "_" + first + "_" + last] = r
            layer.append(
                [
                    ms,
                    INPUTS[first] + " → " + INPUTS[last],
                    r["totals"][1],
                    ci(r["fewerPP"]),
                    r["totals"][2],
                    ci(r["coveredPP"]),
                    f"{b['ordinary'] - a['ordinary']:+} / {b['confusable'] - a['confusable']:+}",
                ]
            )
    write(RESULTS / "sensitivity.json", results)
    r = results["system"]["100_adaptive"]
    top = ", ".join(map(str, r["biggest"]))
    text = [
        "# Do the same changes appear across recordings?",
        f"The {r['totals'][0]} annotated words fall into **{r['groups']} linked groups**. The largest three contribute {top} words respectively. Only {r['rest'][0]} targets remain when all three are omitted. A group links appearances of the same known speakers and recordings. This is not a count of individual speakers.",
        "This post hoc check uses the same locked predictions as the [main comparison](EARLYBIRD_RECOVERY_TABLES.md). No decision, weight or threshold changes. Small positive and negative counts should be read alongside the paired intervals and the two false-alert counts in that report.",
        "## Sensitivity to sources",
        "Positive counts favor the main verifier over the reference. **Net** means fewer completely audible words. **Covered** is the change in correct-class first-sound coverage. Each range is the remaining overall change after leaving out any one linked group. Wins and losses count groups in which the measure improved or worsened, with ties omitted. The last column excludes the three largest groups together and reports net / covered. Counts are unscaled.",
        table(
            "ms|Reference|Net|Omit one|Wins / losses|Covered|Omit one|Wins / losses|Omit top three",
            system,
        ),
        "## Layer changes on the same words",
        "Changes are relative to the input on the left. Positive target changes favor the right side. Intervals are pointwise 95% percentiles in percentage points from 5,000 paired group resamples. Positive false changes mean **more** ordinary / similar alerts. These models share a cost assumption and a development budget, while actual test alert counts differ. This study compares specific trained heads. It cannot identify a causal effect of a layer independent of training randomness or compression.",
        table("ms|Change|Net|Interval (pp)|Covered|Interval (pp)|False change", layer),
        "The holdout was already used in earlier rounds. The estimates are exploratory and no multiple-testing adjustment has been applied. Confirmation requires new shows, with thresholds fixed before collection.",
    ]
    NOTES.write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print(NOTES, digest(NOTES))


if __name__ == "__main__":
    report()
