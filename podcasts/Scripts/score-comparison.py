"""Score sealed traces, then package the two replays for offline iPhone A/B tests."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import wave

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/podcasts/paired"
RESOURCES = ROOT / "podcasts/App/Resources"
ENGINES = ("nemotron", "apple")
DELAYS = (100, 250, 500, 3000)
GUARD = 20
TAIL = 240


def edits(alerts, budget, end, lead=None):
    # Conservative, deliberately identical "empty the buffer" player. No
    # predicted duration, final transcript timestamps, or labels in this step.
    cuts = []
    for event in alerts:
        start = max(0, ((event["ready"] + GUARD - budget + 19) // 20) * 20)
        if lead is not None:
            start = max(start, event["heard"] - lead)
        stop = min(end, event["heard"] + TAIL)
        if stop <= start:
            continue
        if cuts and cuts[-1][1] >= start:
            cuts[-1][1] = max(stop, cuts[-1][1])
        else:
            cuts.append([start, stop])
    return cuts


def associate(words, alerts):
    # First irreversible same-class alert, no oracle assignment except in
    # scoring. In the one overlap use the most recent eligible occurrence.
    pairs = {}
    for index, alert in enumerate(alerts):
        possible = [i for i, word in enumerate(words) if i not in pairs and word["label"] == alert["label"]
                    and word["a"] <= alert["heard"] <= word["b"] + max(DELAYS)]
        if possible:
            pairs[possible[-1]] = index
    return pairs


def overlap(c, cuts):
    return sum(max(0, min(b, c["b"]) - max(a, c["a"])) for a, b in cuts)


def quantiles(values):
    if not values:
        return {}
    v = sorted(values)
    return {"p50": statistics.median(v), "p95": v[math.ceil(.95*len(v))-1], "max": v[-1]}


def score(reference, alerts, budget, lead=None):
    duration = (reference["samples"]+15)//16
    cuts = edits(alerts, budget, duration, lead)
    clips = reference["clips"]
    words = [w for c in clips for w in c["events"]]
    pairs = associate(words, alerts)
    counts = Counter(dict.fromkeys(["byStart", "byFirst", "full", "partial", "missed", "tailCovered",
                                    "matchedFull", "firstAvailable", "firstAgreed", "agreedTailCovered"], 0))
    details, offsets = [], []
    for i, w in enumerate(words):
        e = alerts[pairs[i]] if i in pairs else None
        if e:
            offsets.append(e["ready"]-w["a"])
        on_time = bool(e and e["ready"] <= w["a"] + budget)
        by_first = bool(e and e["ready"] <= w.get("first", w["a"]) + budget)
        counts.update(byStart=int(on_time), byFirst=int(by_first))
        removed = overlap(w, cuts)
        outcome = "full" if removed == w["b"]-w["a"] else "partial" if removed else "missed"
        counts[outcome] += 1
        matched = edits([e], budget, duration, lead) if e else []
        counts["matchedFull"] += int(overlap(w, matched) == w["b"]-w["a"])
        # Where the isolated phoneme alignment fails, give no extra leeway.
        tail = any(a <= w.get("first", w["a"]) and b >= w["b"] for a,b in cuts)
        counts.update(tailCovered=int(tail), firstAvailable=int("first" in w),
                      firstAgreed=int(w.get("agreement", False)),
                      agreedTailCovered=int(tail and w.get("agreement", False)))
        details.append(dict(a=w["a"], word=w["word"], at=e["ready"]-w["a"] if e else None,
                            byStart=on_time, audibleMS=w["b"]-w["a"]-removed, outcome=outcome, tail=tail))
    controls = {}
    for name in ["ordinary", "confusable"]:
        group = [c for c in clips if c["kind"] == name]
        controls[name] = dict(clips=len(group), touched=sum(overlap(c, cuts) > 0 for c in group),
                              ms=sum(overlap(c, cuts) for c in group), totalMS=sum(c["b"]-c["a"] for c in group))
    unmatched = [[a,b] for a,b in cuts if not any(w["a"] < b and w["b"] > a for w in words)]
    removed = sum(b-a for a,b in cuts)
    return dict(targets=len(words), **counts, alerts=len(alerts), recognized=len(pairs),
                unmatchedAlerts=len(alerts)-len(pairs), unmatchedCuts=len(unmatched),
                controlClips=sum(x["touched"] for x in controls.values()),
                controlMS=sum(x["ms"] for x in controls.values()), controls=controls,
                editedMS=removed, outsideTargetMS=removed-sum(overlap(w,cuts) for w in words),
                reactionMS=quantiles(offsets), cuts=cuts, details=details)


def difference(reference, x, y, field):
    # Preserve paired decisions and keep excerpts from a recording together.
    groups = defaultdict(list)
    position = 0
    for c in reference["clips"]:
        for _ in c["events"]:
            groups[c["clip"].rsplit("_", 1)[0]].append(position)
            position += 1
    def value(d):
        return int(d["outcome"] == "full") if field == "full" else int(d[field])
    pairs = [(value(a), value(b)) for a,b in zip(x["details"], y["details"], strict=True)]
    rows = [(sum(pairs[i][0]-pairs[i][1] for i in idx), len(idx)) for idx in groups.values()]
    rng = random.Random(20261227)
    estimates = []
    for _ in range(5000):
        diffs, sizes = zip(*rng.choices(rows, k=len(rows)))
        estimates.append(100*sum(diffs)/sum(sizes))
    estimates.sort()
    return dict(both=pairs.count((1,1)), onlyNemotron=pairs.count((1,0)), onlyApple=pairs.count((0,1)),
                neither=pairs.count((0,0)), gapPoints=round(100*sum(a-b for a,b in pairs)/len(pairs), 2),
                pairedInterval=[round(estimates[i], 2) for i in (125,4874)])


def validate(trace, reference):
    assert trace["pcmSha256"] == reference["pcmSha256"] and trace["samples"] == reference["samples"]
    assert trace["lastHeard"] >= math.ceil(reference["samples"]/16) + max(DELAYS)
    assert trace["elapsedMS"] >= trace["lastHeard"]
    assert trace["results"] > 0
    previous = 0
    for e in trace["alerts"]:
        assert 1 <= e["label"] <= 5 and previous <= e["ready"] <= trace["elapsedMS"]
        assert 0 < e["heard"] <= min(trace["lastHeard"], e["ready"])
        previous = e["ready"]


def compare(name, install=False, directory=OUT):
    ref = json.loads((OUT / f"{name}-reference.json").read_text())
    wav = OUT / "test.wav" if name == "test" else RESOURCES / "PodcastMix.wav"
    resource = "Comparison" + name.capitalize()
    with wave.open(str(wav), "rb") as f:
        assert (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getnframes()) == (16000,1,2,ref["samples"])
        assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == ref["pcmSha256"]
    traces = {k: json.loads((directory / f"{name}-{k}.json").read_text()) for k in ENGINES}
    for tr in traces.values():
        validate(tr, ref)
    report = {}
    for budget in DELAYS:
        table = {k: score(ref, tr["alerts"], budget) for k, tr in traces.items()}
        # Sensitivity only. Remove the measured wait AFTER input submission
        # to show whether one slow compute step would change the conclusion.
        sensitivity = {}
        for engine, trace in traces.items():
            optimistic = score(ref, [dict(a,ready=a["heard"]) for a in trace["alerts"]], budget)
            sensitivity[engine] = {k: optimistic[k] for k in ("byStart","full","tailCovered")}
        report[budget] = dict(table, noPostInputWait=sensitivity,
                              paired={field: difference(ref, *table.values(), field)
                                      for field in ("byStart", "full", "tail")})
        if budget == 3000:
            # Explicit optional listening control, separate from the frozen
            # common policy used to report the four main operating points.
            report[budget]["shorter"] = {k: score(ref, tr["alerts"], budget, 1500) for k, tr in traces.items()}
        for k, x in table.items():
            print(name, budget, k, *(f"{field}={x[field]}" for field in
                  ["byStart","byFirst","full","partial","missed","tailCovered","matchedFull","controlClips","controlMS","unmatchedAlerts"]))
    dest = directory / f"{name}-report.json"
    dest.write_text(json.dumps(report, indent=2)+"\n")
    # Stable, spreadsheet-friendly pairs. One row per source excerpt and
    # budget, with adjacent predictions and coverage for the two methods.
    with (directory / f"{name}-pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        fields = ("alert_after_onset_ms","ready_in_time","outcome","target_ms_left",
                  "first_sound_ok","clip_ms_removed")
        writer.writerow(["clip_number","source","kind","label","buffer_ms","shorter_edits"] +
                        [k+"_"+f for k in ENGINES for f in fields])
        for budget, table in report.items():
            views = [(False,table)]
            if "shorter" in table:
                views.append((True, table["shorter"]))
            for shorter, results in views:
                lookup = {k: {d["a"]:d for d in results[k]["details"]} for k in ENGINES}
                for i,c in enumerate(ref["clips"]):
                    event = c["events"][0] if c["events"] else None
                    row = [i+1,c["clip"],c["kind"],event["word"] if event else "",budget,int(shorter)]
                    for k in ENGINES:
                        removed = overlap(c,results[k]["cuts"])
                        if event:
                            d = lookup[k][event["a"]]
                            row.extend([d["at"],int(d["byStart"]),d["outcome"],d["audibleMS"],int(d["tail"]),removed])
                        else:
                            row.extend(["","","cut" if removed else "clean","","",removed])
                    writer.writerow(row)
    if install:
        if name == "test":
            shutil.copyfile(wav, RESOURCES / "ComparisonTest.wav")
        (RESOURCES / f"{resource}.json").write_text(json.dumps(dict(ref, **traces), separators=(",",":"))+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tracks", nargs="+", choices=("mix","test"))
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    for track in args.tracks:
        compare(track, args.bundle, args.directory)
