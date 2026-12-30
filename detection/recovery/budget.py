"""Post hoc cost scenarios for the seven locked probes. Never select a threshold here."""

from pathlib import Path

import numpy as np

from ..audit_replay import check_costs
from ..bird_io import digest, read
from ..earlybird_corpus import write
from ..replay import order_hash
from .common import BUDGETS, OUT
from .decision import adjusted, branches, events
from .evaluate import differences, intervals
from .grading import Corpus, pending
from .live import distribution
from .probe_eval import ROOT, locked, scores
from .report import INPUTS, ci, pair, table

NOTES = Path("docs/EARLYBIRD_FEATURE_COSTS.md")
RESULTS = ROOT / "processing.json"


def archived(d):
    """Recover every step in original manifest order. Require the same speech model."""
    path = OUT.parent / "replay/teacher/podcasts"
    info = read(path / "inputs.json")
    checksum = read(OUT.parent / "nemotron-80-test/summary.json")["model_sha256"]
    assert info["variant"] == "teacher" and info["order"] == order_hash(d.rows)
    assert checksum == info["weights"]["nemotron-3.5-asr-streaming-0.6b/model.safetensors"]
    result = np.empty(len(d.costs), dtype=float)
    i = 0
    for file in sorted(path.glob("live-*.json")):
        header = read(file)
        target = file.with_suffix(".npy")
        assert digest(target) == header["timing"] and int(file.stem.split("-")[-1]) == i
        chunk = np.load(target, allow_pickle=False)
        offset = 0
        for rec in header["rows"]:
            row = d.rows[i]
            assert row["id"] == rec["id"]
            n = d.lens[i]
            idx = d.off[i]
            values = chunk[offset : offset + n]
            check_costs(row, rec, values)
            result[idx : idx + n] = values
            offset += n
            i += 1
        assert offset == len(chunk)
    assert i == len(d.rows) and len(result) == 710968
    return result


def playback(d, y, rule, ms, waits):
    base, options = branches(d.m, y, d.off, ms)
    values = adjusted(options[rule["shape"]], rule["penalty"])
    alerts = events(base, values, np.arange(len(values)), d.owners, d.off, rule["threshold"])
    rec = d.playback(alerts, ms, 240, waits, details=True, check=True)
    out = {"replay": rec["stats"]}
    for cost in [8, 20, 40]:
        out[str(cost)] = d.playback(alerts, ms, 240, float(cost))["stats"]
    return rec, out


def measure():
    settings = locked()["selected"]
    ref = read(ROOT / "conditions.json")
    d = Corpus("test")
    full = archived(d)
    costs = {"early": d.costs + 1.0, "large": full + 1.0, "serial": full + d.costs + 1.0}
    waits = {k: pending(c, d.lens) for k, c in costs.items()}
    reports = {str(ms): {} for ms in BUDGETS}
    primary = {ms: d.baseline("adaptive", ms) for ms in BUDGETS}
    for key in INPUTS:
        path = (
            "early" if key == "early20" else "serial" if key in ("cross", "combined") else "large"
        )
        v = scores("test", key)
        for ms in BUDGETS:
            cfg = settings[key][str(ms)]
            rec, row = playback(d, v, cfg, ms, waits[path])
            assert row["8"] == ref[key][str(ms)]
            diff = differences(primary[ms], rec)
            paired = intervals(d, primary[ms], rec, "speaker")
            reports[str(ms)][key] = {**row, "adaptive": diff, "path": path, "paired": paired}
            print(
                key,
                ms,
                [rec["stats"][k] for k in ("accepted", "open", "ordinary", "confusable")],
                "net",
                diff["net"],
                "on time",
                diff["netPass"],
                "within",
                diff["within"],
                flush=True,
            )
    output = {
        "probes": digest(ROOT / "lock.json"),
        "test": digest(OUT / "test/receipt.json"),
        "cost": {k: distribution(v) for k, v in costs.items()},
        "results": reports,
    }
    write(RESULTS, output)
    return output


def render(info):
    rows = info["results"]

    def iterate():
        for ms, results in rows.items():
            for k, item in results.items():
                yield ms, INPUTS[k], item, item["replay"], item["adaptive"]

    labels = {"early": "Earlybird", "large": "Full Nemotron", "serial": "Full Nemotron + Earlybird"}

    def timing():
        for k, v in info["cost"].items():
            yield [labels[k], *[f"{v[j]:.2f}" for j in ("p50", "p95", "p99")]]

    blocks = [
        "# Can the feature combinations meet playback deadlines?",
        "This timing analysis follows the [fixed-cost feature experiment](EARLYBIRD_FEATURES.md). All seven probes keep their original decisions, thresholds, single training seed and fixed 240 ms hold. Only service time changes. No test observation is used to change a classifier. The comparison is exploratory because it was added after the 8 ms results were known.",
        "## Timing assumptions",
        "The same 710,968 updates were previously timed for both Earlybird and full-precision Nemotron. The [replay code](../detection/recovery/budget.py) checks the audio order, weight digest, each timing shard and its original alert times. It charges the full recorded path, including its original downstream work, then adds 1 ms per step for a new head and interface. For predictions that consume both encoders, add both recorded times on each step. Carry any backlog until the next clip boundary. The layer-16-only case also pays for all 24 layers. The timing comparison does not assume that the model can be truncated for free.",
        table("Charged path including 1 ms|Median (ms)|P95 (ms)|P99 (ms)", timing()),
        "The two encoders were timed in different runs. Their combined times are a scenario, not measurements of the integrated model or a phone. A dedicated implementation might remove unused work or might encounter memory contention. The probes use saved quantized activations. Their decisions have not been verified against a live full-precision dual encoder. Treat this as a guide for the next experiment.",
        "## Paired changes against measured adaptive Earlybird",
        "Positive net means fewer fully audible words. Positive coverage change means more correct first-sound passes. **False** shows ordinary / similar counts. **Within** requires neither count to increase over adaptive Earlybird. See the [primary results](EARLYBIRD_RECOVERY_TABLES.md) for the separate comparison with staged Nemotron.",
        table(
            "ms|Inputs|Covered|Full|Audible|Rescued|Lost|Net|Coverage change|False|Within",
            (
                [
                    ms,
                    name,
                    s["accepted"],
                    s["full"],
                    s["open"],
                    c["rescued"],
                    c["newOpen"],
                    c["net"],
                    c["netPass"],
                    pair(s),
                    "yes" if c["within"] else "no",
                ]
                for ms, name, item, s, c in iterate()
            ),
        ),
        "## Sensitivity to processing time",
        "Each cell gives words covered / words left fully audible. The fixed 8, 20 and 40 ms scenarios assume the same service time for every update. The last column uses the archived service traces described above. Edit rounding can produce abrupt changes at a boundary.",
        table(
            "ms|Inputs|8 ms|20 ms|40 ms|Trace scenario",
            (
                [
                    ms,
                    name,
                    *[
                        str(item[t]["accepted"]) + " / " + str(item[t]["open"])
                        for t in ("8", "20", "40", "replay")
                    ],
                ]
                for ms, name, item, s, c in iterate()
            ),
        ),
        "## Paired uncertainty and collateral effects",
        "Intervals use 5,000 paired resamples of linked speaker and recording groups. They show differences from adaptive Earlybird in percentage points. Alert rate changes are per hour. Positive saved seconds mean less target leakage. Positive control time means more clean audio removed. These pointwise intervals omit model-training and timing uncertainty.",
        table(
            "ms|Inputs|Net pp|Coverage pp|Ordinary/h|Similar/h|Beyond saved (s)|Extra control time (s)",
            (
                [
                    ms,
                    name,
                    ci(item["paired"]["targets"]["netPP"]),
                    ci(item["paired"]["targets"]["passPP"]),
                    ci(item["paired"]["ordinary"]["extraPH"]),
                    ci(item["paired"]["confusable"]["extraPH"]),
                    f"{c['savedMS'] / 1000:+.2f}",
                    f"{(c['ordinaryMS'] + c['confusableMS']) / 1000:+.2f}",
                ]
                for ms, name, item, s, c in iterate()
            ),
        ),
    ]
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    NOTES.write_text(render(measure()), encoding="utf-8")
