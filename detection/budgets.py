"""How much speech is still available to mute with a short fixed playback delay?"""

import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from .corpus import ROOT, dataset, write
from .field import SETS, recordings
from .progress import report
from .score import output_path, pair, predictions


def read(path):
    return json.loads(path.read_text())


BUDGETS = (0, 99, 150, 200, 250, 300, 350, 400, 500, 750, 1000)
# Use 99 ms for a concrete playback setting below 100. The strict correctness
# count is separate, so times in (99,100) are included for the user's goal.


def opportunity(rows, events, delays=None, extra=0):
    """Optimistic masking opportunities. Unmatched words stay entirely audible."""
    elapsed, duration = [], []
    words = defaultdict(Counter)
    by_group = defaultdict(Counter)
    for r in rows:
        if not r["times"]:
            continue
        key = r["id"]
        matched = pair(r, events[key])
        for i, ((start, stop), word) in enumerate(zip(r["times"], r["words"], strict=True)):
            if stop <= start:
                raise ValueError("Unusable word boundaries")
            t = matched.get(i)
            delay = np.inf
            if t is not None:
                cost = delays[key][t] if delays is not None else 0
                if cost < 0 or not np.isfinite(cost):
                    raise ValueError("Unexpected processing time")
                delay = t - start + cost + extra
            elapsed.append(delay)
            duration.append(stop - start)
            rec = dict(
                total=1,
                under100=int(delay < 100),
                by250=int(delay <= 250),
                by350=int(delay <= 350),
                by500=int(delay <= 500),
            )
            words[word].update(rec)
            by_group[r["speaker"]].update(rec)
    dt = np.asarray(elapsed)
    length = np.asarray(duration)
    cuts = {}
    for budget in BUDGETS:
        exposed = np.clip(dt - budget, 0, length)
        cuts[str(budget)] = dict(
            full=int((exposed == 0).sum()),
            part=int(((exposed > 0) & (exposed < length)).sum()),
            none=int((exposed >= length).sum()),
            remaining_fraction=(1 - float(exposed.sum() / length.sum())) if len(dt) else None,
        )
    return dict(
        targets=len(dt),
        under100=int(np.sum(dt < 100)),
        cuts=cuts,
        words=dict(words),
        groups=dict(by_group),
    )


def check(point, score):
    if point["targets"] != score["timed_targets"]:
        raise ValueError("Timing sample mismatch")
    for ms in (250, 350, 500, 750, 1000):
        if point["cuts"][str(ms)]["full"] != score["by" + str(ms)]:
            raise ValueError("Timing count changed")
    if point["under100"] != score.get("under100", point["under100"]):
        raise ValueError("Sub-100 count changed")


def publish_points(base, point, summary, reserve=False):
    check(point, summary)
    tag = "r" if reserve else "by"
    values = {base + tag + "100": point["under100"]}
    for ms in (0, 99, 150, 200, 250, 300, 350, 400, 500, 750, 1000):
        item = point["cuts"][str(ms)]
        values[base + tag + str(ms)] = item["full"]
        if ms in (99, 250):
            values[base + tag + str(ms) + "_part"] = item["part"]
    return values


def batch(split):
    rows = dataset(split)
    results = {}
    values = {}
    for path in sorted(ROOT.glob(f"score-*-{split}.json")):
        model = path.name.removeprefix("score-").removesuffix(f"-{split}.json")
        if "closed" in model:
            continue
        events = predictions(output_path(split, model), "early")
        if model.startswith("nemo") and model.endswith("fast"):
            events = {k: [[c, t - 80] for c, t in v] for k, v in events.items()}
        clocks = {}
        for reserve, suffix in ((0, ""), (40, "-reserve")):
            ref = ROOT / f"score-{model}-{split}{suffix}.json"
            if not ref.is_file():
                continue
            point = opportunity(rows, events, extra=reserve)
            values.update(publish_points(f"{split}_{model}_", point, read(ref), bool(reserve)))
            clocks[str(reserve)] = point
        results[model] = clocks
        print(
            split,
            model,
            "under100, 250, 350, 500",
            [
                [p["under100"], *(p["cuts"][k]["full"] for k in ("250", "350", "500"))]
                for p in clocks.values()
            ],
            flush=True,
        )
    write(ROOT / f"budgets-{split}.json", results)
    report(**values)


def replay(variant, cohort):
    from .audit_replay import records

    folder = ROOT / "replay" / variant / cohort
    rows = recordings(cohort)
    src, times, stats, _ = records(folder, rows)
    rec = read(folder / "summary.json")
    if stats["steps"] != rec["steps"]:
        raise ValueError("Different replay duration")
    values = {}
    result = {}
    for mode, stats in rec["policies"].items():
        events = {r["id"]: r["events"][mode] for r in src}
        p = opportunity(rows, events, times)
        extra = opportunity(rows, events, times, extra=20)
        key = f"replay_{SETS.index(cohort) + 1}_{variant}_{mode}_"
        values.update(publish_points(key, p, stats["observed"]))
        values[key + "guard100"] = extra["under100"]
        values[key + "guard250"] = extra["cuts"]["250"]["full"]
        result[mode] = dict(observed=p, plus20=extra)
        print(
            variant,
            cohort,
            mode,
            "under100 and 250",
            p["under100"],
            p["cuts"]["250"]["full"],
            "of",
            p["targets"],
            flush=True,
        )
    write(folder / "budgets.json", result)
    report(**values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+")
    p.add_argument(
        "--sets",
        nargs="+",
        choices=SETS,
        default=["podcasts", "calls", "interviews", "cv-adapt", "libri"],
    )
    args = p.parse_args()
    if args.variants:
        for variant in args.variants:
            if not variant.replace("-", "").isalnum():
                p.error("Unexpected variant")
            for cohort in args.sets:
                replay(variant, cohort)
    else:
        batch("dev")
        batch("test")


if __name__ == "__main__":
    main()
