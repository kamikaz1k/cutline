"""Export aggregate counts only. No device addresses, word text, clip IDs or private paths."""

import csv
import io
from pathlib import Path

from .artifacts import LOCK, locked
from .evaluate import GRIDS, RESULT
from .paths import BUDGETS, OUT, digest, read
from .policy import CAPS

CSV = OUT / "aggregate.csv"
NAMES = {100: "adaptive_earlybird", 250: "direct_second_head", 500: "staged_nemotron"}
FIELDS = {
    "targets": "n",
    "on_time": "accepted",
    "whole_word": "full",
    "fully_audible": "open",
    "class_matched": "matched",
    "ordinary_fp": "ordinary",
    "soundalike_fp": "confusable",
    "unmatched_on_positives": "unmatched",
    "ordinary_muted_ms": "ordinaryMS",
    "soundalike_muted_ms": "confusableMS",
    "outside_target_ms": "extraMS",
    "residual_after_phone_ms": "pastMS",
}


def method(grid, ms, tag):
    if tag == "prior":
        if grid == 10 and ms == 250:
            return "previous_tuned_nemotron_matched"
        return NAMES[ms]
    if tag == "old":
        return "previous_tuned_nemotron_matched"
    return {"fast": "cadence20", "slow": "cadence80_recalibrated", "thin": "cadence80_same_rule"}[
        tag.split("-")[0]
    ]


def records(doc):
    for grid in GRIDS:
        for ms in BUDGETS:
            scores = doc["results"][str(grid)][str(ms)]
            old = scores["prior"]["stats"]
            for tag in ["prior", "old"] + [
                f"{k}-{t}"
                for t in ("primary", "strict", "matched")
                for k in ("fast", "slow", "thin")
            ]:
                row = scores[tag]
                s = row["stats"]
                within = s["ordinary"] <= old["ordinary"] and s["confusable"] <= old["confusable"]
                diff = s["accepted"] - old["accepted"]
                pair = row.get("versus", {}).get("prior", {})
                if pair:
                    assert pair["win"] == (within and diff > 0)
                ci = pair.get("intervals", {}).get("targets", {}).get("passPP", [None, None])
                setting = row.get("setting", {})
                result = {
                    "edit_ms": grid,
                    "delay_ms": ms,
                    "role": tag,
                    "method": method(grid, ms, tag),
                    "epoch": setting.get("name", "").removeprefix("step"),
                    "ordinary_hours": doc["hours"]["ordinary"],
                    "soundalike_hours": doc["hours"]["confusable"],
                    **{field: s[k] for field, k in FIELDS.items()},
                    "on_time_pct": round(100 * s["accepted"] / s["n"], 3),
                    "reference": method(grid, ms, "prior"),
                    "delta_on_time": diff,
                    "within_both_limits": int(within),
                    "within_all_three": int(within and s["unmatched"] <= old["unmatched"]),
                    "gained": pair.get("addedPass"),
                    "lost": pair.get("lostPass"),
                    "delta_pp_ci_low": ci[0],
                    "delta_pp_ci_high": ci[1],
                    "on_time_common_8ms": row.get("common", {}).get("accepted"),
                    "on_time_slower": row.get("slower", {}).get("accepted"),
                }
                assert s["full"] <= s["accepted"] <= s["matched"] <= s["n"] == 938
                yield result


def save(path=CSV):
    locked()
    doc = read(RESULT)
    assert doc["lock"] == digest(LOCK)
    rows = list(records(doc))
    assert len(rows) == len(GRIDS) * sum(2 + 3 * len(CAPS[m]) for m in BUDGETS)
    buffer = io.StringIO(newline="")
    out = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    data = buffer.getvalue()
    assert all(x not in data for x in ("/Users/", "http:", "https:", "@", "ap-", ".wav", "/tmp/"))
    Path(path).write_text(data)
    return len(rows)


if __name__ == "__main__":
    print(save(), "aggregate rows")
