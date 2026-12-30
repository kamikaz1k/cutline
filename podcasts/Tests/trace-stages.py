"""Identify the route for each observed original alert without training or changing thresholds.

Run the summaries with .trainenv. The optional --capture step uses the original
local MLX environment, verifies all alerts against the saved int4 streaming
run, and stops at the last relevant alert in each excerpt. No speech is saved.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from detection.corpus import audio, dataset, digest
from detection.staged import Backstop, StagedGate, load_rule, smooth

FOLDER = Path("artifacts/detection/replay/int4/podcasts")
CHECKS = Path("artifacts/podcasts/checks")
MARKS = CHECKS / "staged-paths"
OUT = CHECKS / "staged-summary.json"


def read(file):
    return json.loads(file.read_text())


def recordings():
    return {r["id"]: r["events"] for file in sorted(FOLDER.glob("live-*.json"))
            for r in read(file)["rows"]}


class Trace:
    """Read the two acoustic scores before the normal max and cooldown logic."""
    def __init__(self, rule):
        self.rule = rule
        self.gate = StagedGate(rule)
        self.route = []

    def push(self, margins):
        before = self.gate
        now = smooth(margins[:2], before.previous)
        second = (np.float32(self.rule.second) * now[1]
                  + np.float32(1-self.rule.second) * before.early[0]
                  + np.float32(self.rule.boost))
        event = before.push(margins)
        if event:
            k = event[0] - 1
            direct = now[0, k] >= self.rule.threshold
            assert direct or second[k] >= self.rule.threshold
            self.route.append([*event, "direct" if direct else "recheck"])
        return event


def capture(pace):
    from detection.replay import chunks, configure
    from detection.staged_replay import WithStage

    expected = recordings()
    rule = load_rule()
    settings = read(FOLDER / "staged-inputs.json")
    assert settings["rule"] == digest(Path("models/detection/early-staged.json"))
    manifest = read(FOLDER / "inputs.json")
    assert manifest["variant"] == "int4"
    for filename in ("early-head.json", "encoder-4.json"):
        assert manifest["weights"][filename] == digest(Path("models/detection") / filename)
    make, _ = configure("int4")
    MARKS.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i, row in enumerate(dataset("test")):
        label = expected[row["id"]]
        if label["staged"]:
            tasks.append((i, row, label, label["staged"][-1][1]))
    steps = sum((end-20)//80+1 for _, _, _, end in tasks)
    print(len(tasks), "prefixes,", steps, "checks", flush=True)
    processed = 0
    for j, (index, row, label, last) in enumerate(tasks, 1):
        dest = MARKS / f"{index:05d}.json"
        receipt = dict(source=row["sha256"], rule=settings["rule"], last=last,
                       weights=manifest["weights"]["encoder-4.json"])
        if dest.exists():
            previous = read(dest)
            assert previous["inputs"] == receipt
            assert [r[:2] for r in previous["paths"]] == label["staged"]
            processed += (last - 20)//80 + 1
            continue
        x = audio(row)
        assert hashlib.sha256((x*32768).astype("<i2").tobytes()).hexdigest() == row["sha256"]
        model = WithStage(make(), rule)
        trace = Trace(rule)
        class Capture:
            def __init__(self, base):
                self.base = base

            def step(self, vector):
                result = self.base.step(vector)
                trace.push(result)
                return result
        model.model.classifier = Capture(model.model.classifier)
        checks = {k: [] for k in ("staged", "stagedtext", "nemo80fast")}
        for tick, data in enumerate(chunks(x)):
            start = time.perf_counter()
            seen = model.step(data)
            processed += 1
            for key in checks:
                checks[key].extend(seen[key])
            remain = pace/1000 - (time.perf_counter() - start)
            if remain > 0:
                time.sleep(remain)
            if tick*80 + 20 >= last:
                break
        for key, value in checks.items():
            assert value == [e for e in label[key] if e[1] <= last], (index, key, value, label[key])
        assert [r[:2] for r in trace.route] == label["staged"]
        tmp = dest.with_suffix(".new")
        tmp.write_text(json.dumps(dict(inputs=receipt, paths=trace.route)))
        tmp.replace(dest)
        if j == 1 or j % 25 == 0 or j == len(tasks):
            print(j, "of", len(tasks), "prefixes,", processed, "of", steps, "checks", flush=True)
    print("Verified", processed, "checks", flush=True)


def audit_mix():
    from detection.tokens import Tracker
    p = CHECKS.parent / "paired"
    vocab = read(p / "NemoStream.json")["vocabulary"]
    rule = load_rule()
    trace = Trace(rule)
    fallback = Backstop(rule)
    words = Tracker()
    result = []
    for i, step in enumerate(read(p / "native-5.json")):
        ms = 20+i*80
        event = trace.push(np.array(step["margins"], np.float32).reshape(2,5))
        n = len(words.early)
        for token in step["tokens"]:
            words.push(vocab[token], ms)
        spelling = words.early[n:]
        alerts = fallback.step([event] if event else [], spelling)
        assert [k for k, _ in alerts] == step["alerts"]
        for e in alerts:
            route = trace.route[-1][2] if e == event else "spelling"
            result.append(dict(ms=ms, route=route, text=e in spelling))
    masks = read(CHECKS / "first-build6.json")["streams"]["staged-500"]["replacements"]
    assert [[e["ms"]-500, e["ms"]+240] for e in result] == masks
    return result


def summarize(require_routes):
    from detection.recovery.grading import Corpus
    from detection.recovery.evaluate import details
    from detection.nemotune.precision import check_grids

    d = Corpus("test")
    saved = recordings()
    assert len(saved) == len(d.rows) == 10610
    by_mode = {k: {i: saved[r["id"]][k] for i, r in enumerate(d.rows) if saved[r["id"]][k]}
               for k in ("staged", "stagedtext", "nemo80fast")}
    assert by_mode["stagedtext"] == d.nemo
    origins = {}
    rule = load_rule()
    for i, row in enumerate(d.rows):
        speech = saved[row["id"]]
        before = speech["staged"]
        text = speech["nemo80fast"]
        join = Backstop(rule)
        joined = []
        for tick in sorted({t for _, t in before + text}):
            joined += join.step([x for x in before if x[1] == tick], [x for x in text if x[1] == tick])
        assert joined == speech["stagedtext"]
        if before and require_routes:
            record = read(MARKS / f"{i:05d}.json")
            assert record["inputs"]["source"] == row["sha256"]
            assert record["inputs"]["rule"] == digest(Path("models/detection/early-staged.json"))
            assert record["inputs"]["weights"] == digest(Path("models/detection/encoder-4.json"))
            assert [p[:2] for p in record["paths"]] == before
            for c, t, origin in record["paths"]:
                origins[i,c,t] = origin
    out = dict(mix=audit_mix(), study={})
    locked = read(Path("artifacts/detection/nemotron-finetune/results/prior-grid.json"))
    for ms in (100, 250, 500, 600, 750, 1000, 1500, 2000, 3000):
        all_rows = {}
        record = out["study"][ms] = {}
        for mode, events in by_mode.items():
            baseline = d.playback(events, ms, 240, d.nemo_times, details=True)
            if mode == "stagedtext" and ms <= 500:
                assert baseline["stats"] == details("nemotron", ms)["stats"]
            score = check_grids(d, baseline, ms, 240, d.nemo_times)
            if mode == "stagedtext" and ms <= 500:
                assert score["stats"] == locked["results"][str(ms)]["nemotron"]
            record[mode] = {k: score["stats"][k] for k in
                            ("n", "accepted", "matched", "full", "open", "ordinary", "confusable",
                             "ordinaryMS", "confusableMS", "pastMS", "extraMS", "unmatched", "usable",
                             "playedFull", "audibleMS")}
            all_rows[mode] = score["words"]
        accepted = Counter()
        rescued = []
        touched = 0
        for a, b in zip(all_rows["staged"], all_rows["stagedtext"], strict=True):
            assert (a["clip"], a["index"], a["label"]) == (b["clip"], b["index"], b["label"])
            assert not a["matched"] or b["matched"]
            assert not a["accepted"] or b["accepted"]
            assert b["open"] <= a["open"]
            touched += int(a["open"] and not b["open"])
            if not a["matched"] and b["matched"]:
                rescued.append(b)
            if b["accepted"]:
                key = (b["clip"], b["label"], b["t"])
                if [b["label"], b["t"]] in by_mode["staged"].get(b["clip"], []):
                    accepted[origins[key] if require_routes else "acoustic"] += 1
                else:
                    assert [b["label"], b["t"]] in by_mode["nemo80fast"][b["clip"]]
                    accepted["spelling"] += 1
        assert len(rescued) == 89
        assert all(e["latency"] + 20 > 500 + e["p"] - e["a"] for e in rescued)
        record["acceptedByRoute"] = dict(accepted)
        record["touched"] = touched
        record["extraMatches"] = len(rescued)
        record["additionalOnTime"] = sum(e["accepted"] for e in rescued)
        record["partial"] = sum(e["matchedOverlap"] and not e["accepted"] for e in rescued)
        record["tooLate"] = sum(not e["matchedOverlap"] for e in rescued)
        assert record["additionalOnTime"] + record["partial"] + record["tooLate"] == 89
        assert record["additionalOnTime"] == record["stagedtext"]["accepted"] - record["staged"]["accepted"]
        assert all(e["t"] + 240 >= e["b"] for e in rescued)
        if ms <= 500:
            fine = read(Path(f"artifacts/detection/cadence20/results/grid10-{ms}-fast-primary.json"))["words"]
            possible = 0
            for t, a in zip(all_rows["nemo80fast"], fine, strict=True):
                assert all(t[k] == a[k] for k in ("clip", "index", "label", "a", "p", "b"))
                possible += int(t["accepted"] and not a["accepted"])
            record["textOnlyTimelyOutsideTuned"] = possible
        record["latencyMS"] = np.percentile([e["latency"] for e in rescued], [0, 50, 100]).round(2).tolist()
        if ms <= 500:
            assert accepted["spelling"] == 0
            assert record["staged"]["accepted"] == record["stagedtext"]["accepted"]
        if ms == 500:
            assert (touched, record["stagedtext"]["accepted"]) == (45, 741)
        print(ms, record["acceptedByRoute"], "untouched with and without spelling",
              record["stagedtext"]["open"], record["staged"]["open"])
    result = OUT if require_routes else OUT.with_name("staged-no-text.json")
    result.write_text(json.dumps(out, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--routes", action="store_true")
    parser.add_argument("--pace", type=float, default=24)
    args = parser.parse_args()
    if args.capture:
        capture(args.pace)
    else:
        summarize(args.routes)
