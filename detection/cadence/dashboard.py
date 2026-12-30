"""Only aggregate numeric results go to the dashboard."""

import argparse

from .artifacts import LOCK, locked
from .paths import BUDGETS, OUT, ROOT, digest, publish, read


def development():
    """Provisional numbers. The public test result always replaces these."""
    from ..nemotune.calibration import rank
    from .artifacts import NAMES
    from .calibrate import FOLDER, stamp

    complete = []
    rows = []
    for name in NAMES:
        file = FOLDER / (name + ".json")
        if file.exists():
            data = read(file)
            assert data["stamp"] == stamp(name)
            complete.append(name)
            rows.extend(data["rows"])
    assert complete
    result = {"dev_scored": len(complete)}
    for ms in BUDGETS:
        for hop in (20, 80):
            c = max(
                (r for r in rows if r["hop"] == hop and r["ms"] == ms and r["tier"] == "primary"),
                key=rank,
            )
            s = c["dev"]
            assert s["n"] == 764
            for key in ("accepted", "ordinary", "confusable", "open"):
                result[f"v{hop}_{ms}_{key}"] = s[key]
    return result


def training_history():
    """Report the recorded loss curve alongside actual checkpoint evaluations."""
    from ..nemotune.calibration import rank
    from .artifacts import work
    from .calibrate import FOLDER

    sealed = locked()
    _, worker = work()
    values = {"history_size": len(worker["epochs"]), "model_clips": 30768}
    for i, row in enumerate(worker["epochs"], 1):
        values[f"epoch_{i}_loss"] = float(row["loss"])
        values[f"epoch_{i}_stage"] = int(row["phase"])
        values[f"epoch_{i}_seconds"] = float(row["seconds"])
    picks = {int(row["name"][4:]) for row in sealed["settings"]}
    if len(picks) == 1:
        values["winner"] = picks.pop()
    for name, h in sealed["dev"].items():
        path = FOLDER / name
        assert digest(path) == h
        epoch = int(path.stem[4:])
        configs = read(path)["rows"]
        for ms in BUDGETS:
            cfg = max(
                (c for c in configs if c["hop"] == 20 and c["tier"] == "primary" and c["ms"] == ms),
                key=rank,
            )
            for k in ("accepted", "ordinary", "confusable", "n"):
                values[f"checkpoint_{epoch}_{ms}_{k}"] = int(cfg["dev"][k])
    return values


def summary():
    locked()
    doc = read(OUT / "comparison.json")
    assert doc["lock"] == digest(LOCK)
    values = {"ready": 1, "targets": 938, **training_history()}
    for grid, group in doc["results"].items():
        for ms, rows in group.items():
            for label, row in rows.items():
                prefix = f"g{grid}_{ms}_{label.replace('-', '_')}_"
                for k in ("accepted", "full", "open", "ordinary", "confusable", "unmatched"):
                    values[prefix + k] = row["stats"][k]
                for base, x in row.get("versus", {}).items():
                    for k in ("addedPass", "lostPass"):
                        values[prefix + base + "_" + k] = x[k]
                    if "intervals" in x:
                        lo, hi = x["intervals"]["targets"]["passPP"]
                        values[prefix + base + "_low"] = float(lo)
                        values[prefix + base + "_high"] = float(hi)
    path = ROOT / "continuous/test-scores.json"
    if path.is_file():
        from .history import previous_audio

        previous = previous_audio("test")
        live = read(path)
        assert live["lock"] == doc["lock"]
        values["live_ready"] = 1
        for grid, group in live["results"].items():
            for ms, rows in group.items():
                old = previous[int(grid)][int(ms)]
                prefix = f"live_{grid}_{ms}_prior_"
                for k in ("accepted", "open"):
                    values[prefix + k] = old[k]
                for k in ("ordinary", "confusable"):
                    values[prefix + k] = old["unmatchedByTick"][k]
                for tier, row in rows.items():
                    assert row["words"] == 116
                    prefix = f"live_{grid}_{ms}_{tier}_"
                    name = doc["results"][grid][ms]["fast-" + tier]["setting"]["name"]
                    cost = live["processing"][name]["wait"]
                    for k in ("p50", "p99"):
                        values[prefix + k] = cost[k]
                    values[prefix + "max"] = live["processing"][name]["maxWait"]
                    values[prefix + "mean"] = live["processing"][name]["service"]["mean"]
                    for k in ("accepted", "open"):
                        values[prefix + k] = row[k]
                    for k in ("ordinary", "confusable"):
                        values[prefix + k] = row["unmatchedByTick"][k]
    if (OUT / "shifted.json").exists():
        study = read(OUT / "shifted.json")
        assert study["source"] == digest(OUT / "comparison.json")
        values["offsets_ready"] = 1
        for grid, group in study["results"].items():
            for ms, data in group.items():
                prefix = f"offsets_{grid}_{ms}_"
                values[prefix + "all"] = data["fast"]["all"]
                for k in ("accepted", "ordinary", "confusable"):
                    for offset, row in zip(study["offsets"], data["fast"]["alerts"], strict=True):
                        values[prefix + f"{offset}_{k}"] = row[k]
    if (OUT / "bird-pairs.json").exists():
        from .bird_report import dashboard_values

        values.update(dashboard_values())
    if (ROOT / "billing.json").exists():
        values["cost"] = float(read(ROOT / "billing.json")["usd"])
    assert all("g10_" + str(ms) + "_prior_accepted" in values for ms in BUDGETS)
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--finished", action="store_true")
    p.add_argument("--story", action="store_true")
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    v = development() if args.dev else summary()
    if args.finished:
        assert v["live_ready"]
        v["finished"] = 1
    if args.story:
        assert (ROOT / "story.html").is_file()
        v["story"] = 1
    publish(**v)
