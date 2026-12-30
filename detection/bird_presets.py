"""Preselect secondary delay-specific gates using only development clips."""

import numpy as np

from .bird_data import BUDGETS, PILOT, read
from .bird_end import active_trace, dev_study, grade
from .bird_policy import Development, values
from .earlybird_corpus import write


def choose(data, dev, run):
    folder = PILOT / f"run-{run:02d}"
    allrules = read(folder / "search.json")["grid"]
    scores = np.load(folder / "dev.npy", allow_pickle=False, mmap_mode="r")
    result = {}
    selected = read(folder / "selected.json")["20"]
    for limit in (20, 48):
        for delay in BUDGETS:

            def reward(item, delay=delay):
                m = item["metrics"]
                return m[str(delay)] - 0.55 * m["confusable"] + 0.04 * m["matched"], item["score"]

            best = max((rec for rec in allrules if rec["limit"] == limit), key=reward)
            rule = best["rule"]
            events = dev.events(scores, rule)
            assert dev.grade(events) == best["metrics"]
            label = f"delay{delay}_f{limit}"
            target = folder / label
            target.mkdir(exist_ok=True)
            edit = dev_study(dev, data, events, scores, best["metrics"], target)
            result[label] = {
                "delay": delay,
                "limit": limit,
                "rule": rule,
                "extension": edit["selected"]["rule"],
                "metrics": best["metrics"],
                "adaptive": edit["selected"]["counts"][delay],
            }
            print(
                label,
                best["metrics"][str(delay)],
                result[label]["adaptive"]["accepted"],
                best["metrics"]["confusable"],
                flush=True,
            )
    main = dev_study(
        dev, data, dev.events(scores, selected["rule"]), scores, selected["metrics"], folder
    )
    # A stricter sensitivity also caps ordinary and sound-alike errors separately.
    grid = dev.select(scores, selected["rule"]["kind"], True, (20,), near_limit=9)
    best = max(grid, key=lambda r: r["score"])
    dst = folder / "guarded"
    dst.mkdir(exist_ok=True)
    write(dst / "search.json", grid)
    edits = dev_study(dev, data, dev.events(scores, best["rule"]), scores, best["metrics"], dst)
    result["guarded"] = {
        "delay": 250,
        "limit": 20,
        "rule": best["rule"],
        "metrics": best["metrics"],
        "extension": edits["selected"]["rule"],
        "adaptive": edits["selected"]["counts"][250],
    }
    print("guarded", best["metrics"], flush=True)
    write(folder / "profiles.json", result)
    return {
        "extension": main["selected"]["rule"],
        "profiles": {
            key: {k: rec[k] for k in ("delay", "limit", "rule", "extension")}
            for key, rec in result.items()
        },
    }


def replay(scores, service, profile, hop=80):
    """Re-use observed one-gate service times to simulate one alternative at a time."""
    confidence, labels = values(scores, np.array([0]), profile["rule"])
    available = service.sum(axis=1)
    events = []
    pending = [0] * 6
    for i in np.flatnonzero(confidence >= profile["rule"]["threshold"]):
        t = 20 + int(i) * hop
        c = int(labels[i])
        if t >= pending[c]:
            events.append([c, t])
            pending[c] = t + 720
    waits = {t: float(available[(t - 20) // hop]) for _, t in events}
    trace = active_trace(events, scores, hop=hop, waits=available)
    return {"signals": events, "costs": waits, "trace": trace}


def evaluate_profiles(rows, marks, records, profiles):
    report = {}
    for name, profile in profiles.items():
        outputs = [rec["profiles"][name] for rec in records]
        actual = {i: r["signals"] for i, r in enumerate(outputs)}
        evidence = {i: {int(t): s for t, s in r["trace"].items()} for i, r in enumerate(outputs)}
        times = {i: {int(t): v for t, v in r["costs"].items()} for i, r in enumerate(outputs)}
        fixed = grade(rows, marks, actual, evidence, 240, times=times)
        adaptive = grade(rows, marks, actual, evidence, profile["extension"], times=times)
        longer = grade(rows, marks, actual, evidence, 400, times=times)
        counts = {
            kind: sum(len(actual[i]) for i, r in enumerate(rows) if r["kind"] == kind)
            for kind in ["ordinary", "confusable"]
        }
        report[name] = {"fixed": fixed, "long": longer, "adaptive": adaptive, "alerts": counts}
    return report


def continuous_profiles(detector, source, ref, original, scores, service, callback, hop):
    """Keep the continuous replay's existing association rule and original playback clock."""
    import math

    from .bird_end import endpoint, merged, reach

    words = [w for c in ref["clips"] for w in c["events"]]
    end = math.ceil(ref["samples"] / 16)
    methods = {
        "main": {"rule": detector["rule"], "extension": detector.get("extension", 240)},
        **detector.get("profiles", {}),
    }
    result = {}
    for name, profile in methods.items():
        observed = replay(scores, service, profile, hop)
        alerts = [
            {"label": c, "heard": t, "ready": t + math.ceil(observed["costs"][t])}
            for c, t in observed["signals"]
        ]
        if name == "main":
            assert alerts == source
        pairs = original["associate"](words, alerts)
        report = {"matches": len(pairs), "alerts": len(alerts)}
        for delay in BUDGETS:
            if profile.get("delay", delay) != delay:
                continue
            fixed, _ = callback(ref, alerts, delay)
            outcomes = {}
            for key, rule in (("fixed", 240), ("adaptive", profile["extension"])):
                clips = []
                for event in alerts:
                    t = event["heard"]
                    wait = event["ready"] - t
                    last = endpoint(t, delay, wait, observed["trace"][t], rule)
                    clips.append((reach(t, delay, wait), min(end, last)))
                cuts = merged(clips)
                full = ok = 0
                for i, j in pairs.items():
                    w = words[i]
                    a, b = clips[j]
                    full += int(a <= w["a"] and b >= w["b"])
                    ok += int(a <= w.get("first", w["a"]) and b >= w["b"])
                controls = sum(
                    original["overlap"](c, cuts)
                    for c in ref["clips"]
                    if c["kind"] in ["ordinary", "confusable"]
                )
                outside = sum(b - a for a, b in cuts) - sum(
                    original["overlap"](w, cuts) for w in words
                )
                if key == "fixed":
                    assert [full, ok, controls, outside] == [
                        fixed["matching"]["full"],
                        fixed["matching"]["accepted"],
                        fixed["player"]["controlMS"],
                        fixed["player"]["outsideTargetMS"],
                    ]
                outcomes[key] = {
                    "accepted": ok,
                    "full": full,
                    "controlMS": controls,
                    "outsideTargetMS": outside,
                }
            report[delay] = outcomes
        result[name] = report
    return result


if __name__ == "__main__":
    import sys

    from .bird_features import Features

    data = Features("dev", verify=False)
    dev = Development(data)
    for s in sys.argv[1:]:
        choose(data, dev, int(s))
