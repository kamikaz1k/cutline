"""One event per word. Separate eventual recognition, timely decisions, and false alarms."""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from matchbox.vocabulary import WORDS

from .corpus import ROOT, dataset, write
from .progress import report

DEADLINES = (250, 350, 500, 750, 1000)


def pair(row, events):
    # Irrevocable alerts can cover at most one occurrence. Within a class take the
    # oldest available unclaimed reference whose end was at most a second ago.
    matched = {}
    for label, decision in sorted(events, key=lambda e: e[1]):
        for i, (category, (start, end)) in enumerate(zip(row["labels"], row["times"])):
            if i not in matched and label == category and start <= decision <= end + 1000:
                matched[i] = decision
                break
    return matched


def measure(rows, outputs, reserve=0, detail=True, compute=None):
    if compute is not None and reserve:
        raise ValueError("Use either observed computation or a constant reserve")
    if len(rows) != len(outputs) or any(r["id"] not in outputs for r in rows):
        raise ValueError("Predictions must cover each clip exactly once")
    total = Counter(
        targets=0,
        hits=0,
        positive_alarms=0,
        timed_targets=0,
        timed_hits=0,
        clean_alarms=0,
        clean_samples=0,
        near_alarms=0,
        near_samples=0,
        all_found=0,
    )
    delays, after_end = [], []
    by_word = defaultdict(Counter)
    groups = defaultdict(Counter)
    for r in rows:
        events = outputs[r["id"]]
        g = groups[r["speaker"]]
        if not r["labels"]:
            group = "clean" if r["kind"] == "ordinary" else "near"
            total[group + "_alarms"] += len(events)
            total[group + "_samples"] += r["samples"]
            if group == "clean":
                g.update(clean_alarms=len(events), clean_samples=r["samples"])
            continue
        hits = sum((Counter(r["labels"]) & Counter(c for c, t in events)).values())
        n = len(r["labels"])
        total.update(
            targets=n,
            hits=hits,
            positive_alarms=len(events) - hits,
            all_found=int(hits == n),
            positive_clips=1,
        )
        g.update(hits=hits, targets=n)
        if not r["times"]:
            continue
        if n != len(r["times"]):
            raise ValueError("Incomplete alignment")
        linked = pair(r, events)
        total.update(timed_targets=n, timed_hits=len(linked))
        g.update(timed_targets=n, timed_hits=len(linked))
        for i, ((on, off), word) in enumerate(zip(r["times"], r["words"], strict=True)):
            counts = by_word[word]
            counts.update(targets=1)
            if i in linked:
                step = reserve if compute is None else compute[r["id"]][linked[i]]
                if not np.isfinite(step) or step < 0:
                    raise ValueError("Invalid processing delay")
                delay = linked[i] - on + step
                delays.append(delay)
                after_end.append(linked[i] - off + step)
                counts.update(hits=1, by500=int(delay <= 500))
                g.update(by500=int(delay <= 500))
    result = dict(total)
    for k in ("near", "clean"):
        h = total[k + "_samples"] / (16000 * 3600)
        result[k + "_hours"] = h
        result[k + "_rate"] = total[k + "_alarms"] / h if h else None
    for t in DEADLINES:
        result[f"by{t}"] = sum(d <= t for d in delays)
    result["under100"] = sum(d < 100 for d in delays)
    result["reserve_ms"] = reserve
    if compute is not None:
        result["measured_compute"] = True
    result["before_end"] = sum(d <= 0 for d in after_end)
    for suffix, arr in (("onset", delays), ("end", after_end)):
        result[suffix + "_ms"] = (
            {str(k): round(float(np.percentile(arr, k)), 2) for k in (10, 50, 90, 95, 99)}
            if arr
            else {}
        )
    if detail:
        result["word"] = dict(by_word)
        result["groups"] = dict(groups)
    return result


def display(data, split, model):
    fields = {
        k: data[k]
        for k in ("hits", "targets", "clean_rate", "near_rate", "clean_alarms", "clean_hours")
    }
    if "by500" in data:
        if "under100" in data:
            fields["by100"] = data["under100"]
        for j, word in enumerate(WORDS):
            row = data.get("word", {}).get(word)
            if row:
                fields[f"w{j}_count"] = row["targets"]
                fields[f"w{j}_by"] = row.get("by500", 0)
        fields.update(
            {
                k: data[k]
                for k in (
                    "timed_targets",
                    "timed_hits",
                    "by250",
                    "by350",
                    "by500",
                    "by750",
                    "by1000",
                )
            }
        )
        if data["onset_ms"]:
            fields.update(median=data["onset_ms"]["50"], p95=data["onset_ms"]["95"])
    report(**{split + "_" + model + "_" + k: v for k, v in fields.items() if v is not None})
    print(split, model, {k: v for k, v in fields.items() if not k.startswith("w")}, flush=True)


def allowance(rows, pred, split, model):
    result = measure(rows, pred, reserve=40)
    write(ROOT / f"score-{model}-{split}-reserve.json", result)
    metrics = {f"{split}_{model}_r{t}": result[f"by{t}"] for t in DEADLINES}
    metrics[f"{split}_{model}_r100"] = result["under100"]
    for j, word in enumerate(WORDS):
        if word in result["word"]:
            metrics[f"{split}_{model}_w{j}_r"] = result["word"][word].get("by500", 0)
    report(**metrics)


def output_path(split, model):
    if model.startswith("nemo"):
        ms = model[4:].removesuffix("fast")
        return ROOT / f"nemotron-{ms}-{split}" / "predictions.json"
    return ROOT / f"{model}-{split}.json"


def predictions(path, kind):
    items = json.loads(path.read_text())
    out = {v["id"]: v[kind] for v in items}
    if len(out) != len(items):
        raise ValueError("Repeated clip ID")
    return out


def analyze(split, model):
    if model == "offline":
        display(json.loads((ROOT / f"parakeet-{split}.json").read_text()), split, model)
        return
    rows = dataset(split)
    for kind in ("early", "closed") if model.startswith("nemo") else ("early",):
        pred = predictions(output_path(split, model), kind)
        if model.startswith("nemo") and model.endswith("fast"):
            pred = {k: [[c, t - 80] for c, t in events] for k, events in pred.items()}
        label = model + ("closed" if kind == "closed" else "")
        rec = measure(rows, pred)
        write(ROOT / f"score-{label}-{split}.json", rec)
        display(rec, split, label)
        allowance(rows, pred, split, label)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    for model in args.models:
        analyze(args.split, model)


if __name__ == "__main__":
    main()
