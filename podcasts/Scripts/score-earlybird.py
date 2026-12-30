"""Score Earlybird and frozen Nemotron traces using the original paired player."""

import argparse
import csv
import hashlib
import json
import math
import runpy
import wave
from pathlib import Path

import numpy as np

from detection.earlybird_metrics import BUDGETS, differences, summarize, word_result
from detection.earlybird_stream import HOP, REVISION, WARM, Alerts, verify

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/podcasts/paired"
RUN = ROOT / "artifacts/podcasts/earlybird"
ORIGINAL = runpy.run_path(str(Path(__file__).with_name("score-comparison.py")))


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    with file.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def hypotheses(path, trace):
    """Rebuild the primary alert trace from raw observations before scoring."""
    ticks = path.with_suffix(".ticks.jsonl")
    assert trace["hashes"] == verify() and trace["revision"] == REVISION
    assert trace["hopSteps"] == HOP and trace["overlapSteps"] == WARM
    assert trace["tickHash"] == digest(ticks)
    policies = {"earlybird": Alerts(), "confidence50": Alerts(0.5), "confidence90": Alerts(0.9)}
    if trace["nextWordGuesses"]:
        policies.update(guess50=Alerts(guess_threshold=0.5), guessAny=Alerts(guess_threshold=0.0))
    output = {k: [] for k in policies}
    done, costs, lag = 0, [], []
    predictions = []
    dropped = 0
    last_words = {}
    for i, line in enumerate(ticks.read_text().splitlines()):
        heard, dispatch, cost, updates = json.loads(line)
        assert heard == trace["phaseMS"] + 80 * i and cost > 0
        earliest = max(heard * 1_000_000, done)
        assert dispatch >= earliest if trace["paced"] else dispatch == earliest
        assert [s[0] for s in updates] == list(range(max(0, (i - WARM) // HOP), i // HOP + 1))
        assert len(updates) == 1 or len(updates) == 2
        done = dispatch + cost
        costs.append(cost / 1e6)
        lag.append((dispatch - heard * 1_000_000) / 1e6)
        for key, words, guesses in updates:
            assert trace["nextWordGuesses"] or not guesses
            for label, _, confidence, _ in words + guesses:
                assert 0 < label <= 5 and 0 <= confidence <= 1
            counts = [sum(w[0] == l for w in words) for l in range(1, 6)]
            if key == updates[0][0] and key in last_words:
                dropped += sum(max(0, a - b) for a, b in zip(last_words[key], counts))
            last_words[key] = counts
        ready = math.ceil(done / 1e6)
        for label, index, confidence, word in updates[0][2]:
            predictions.append(
                {
                    "label": label,
                    "heard": heard,
                    "ready": ready,
                    "index": index,
                    "confidence": confidence,
                    "word": word,
                }
            )
        for name, rule in policies.items():
            for label, confidence, guess in rule.push(updates, heard):
                output[name].append(
                    {
                        "label": label,
                        "heard": heard,
                        "ready": ready,
                        "confidence": confidence,
                        "guessed": guess,
                        "final": False,
                    }
                )
    assert output["earlybird"] == trace["alerts"]
    assert heard == trace["lastHeard"] and ready == trace["elapsedMS"]
    assert len(costs) == trace["results"]
    assert np.isclose(np.percentile(costs, 50), trace["computeP50MS"])
    assert np.isclose(np.percentile(costs, 99), trace["computeP99MS"])
    assert np.isclose(np.percentile(lag, 99), trace["feedP99MS"])
    return output, predictions, dropped


def score(reference, alerts, delay):
    original = ORIGINAL["score"](reference, alerts, delay)
    cases = [(c["clip"], w) for c in reference["clips"] for w in c["events"]]
    pairs = ORIGINAL["associate"]([w for _, w in cases], alerts)
    duration = math.ceil(reference["samples"] / 16)
    rows = []
    for i, (clip, w) in enumerate(cases):
        e = alerts[pairs[i]] if i in pairs else None
        r = word_result(w, e, delay, duration, clip.rsplit("_", 1)[0], clip)
        checks = ORIGINAL["edits"]([e], delay, duration) if e else []
        assert r["full"] == any(a <= w["a"] and b >= w["b"] for a, b in checks)
        assert r["accepted"] == any(a <= w.get("first", w["a"]) and b >= w["b"] for a, b in checks)
        rows.append(r)
    out = summarize(rows)
    assert out["byStart"] == original["byStart"] and out["byFirst"] == original["byFirst"]
    assert out["full"] == original["matchedFull"] and out["accepted"] <= original["tailCovered"]
    assert out["matched"] == original["recognized"]
    return {"matching": out, "player": original}, rows


def forecasts(reference, predictions):
    cases = [w for c in reference["clips"] for w in c["events"]]
    results = {}
    for threshold in [0, 0.5, 0.9]:
        kept = [p for p in predictions if p["confidence"] >= threshold]
        for clock in ["heard", "ready"]:
            # Before onset and within the next second, including both guesses.
            # This diagnostic does not itself create or credit an edit.
            new = {(p["label"], p["heard"]) for p in kept}
            matched = {
                (i, p["heard"])
                for p in kept
                for i, w in enumerate(cases)
                if w["label"] == p["label"]
                and 0 < w["a"] - p["heard"] <= 1000
                and p[clock] < w["a"]
            }
            results[f"{clock}_{threshold}"] = {
                "targetGuessTicks": len(new),
                "preOnsetTicks": len({(cases[i]["label"], t) for i, t in matched}),
                "wordsForecast": len({i for i, _ in matched}),
                "exactWordsForecast": len(
                    {
                        i
                        for i, t in matched
                        if any(p["heard"] == t and p["word"] == cases[i]["word"] for p in kept)
                    }
                ),
                "targets": len(cases),
            }
    return results


def compare(path, name):
    reference = read(BASE / f"{name}-reference.json")
    source = BASE / "test.wav" if name == "test" else ROOT / "podcasts/App/Resources/PodcastMix.wav"
    with wave.open(str(source), "rb") as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes()) == (
            1,
            16000,
            2,
            reference["samples"],
        )
        assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == reference["pcmSha256"]
    nemo = read(BASE / f"{name}-nemotron.json")
    eb = read(path)
    bundled = read(ROOT / f"podcasts/App/Resources/Comparison{name.capitalize()}.json")
    assert dict(bundled, **reference, nemotron=nemo) == bundled
    if name == "test":
        assert digest(source) == digest(ROOT / "podcasts/App/Resources/ComparisonTest.wav")
    for fn, h in nemo["hashes"].items():
        assert digest(ROOT / "models/detection" / fn) == h
    for trace in [eb, nemo]:
        ORIGINAL["validate"](trace, reference)
    if eb["phaseMS"] == 20:
        assert eb["results"] == nemo["results"] and eb["lastHeard"] == nemo["lastHeard"]
    orig = read(BASE / f"{name}-report.json")
    variants, predictions, dropped = hypotheses(path, eb)
    methods = dict(nemotron=nemo["alerts"], **variants)
    report = {
        "track": name,
        "pcmSha256": reference["pcmSha256"],
        "samples": reference["samples"],
        "inputs": {
            s.name: digest(s)
            for s in [path, BASE / f"{name}-nemotron.json", BASE / f"{name}-reference.json"]
        },
        "performance": {
            k: {a: b for a, b in v.items() if a not in ("alerts", "hashes")}
            for k, v in [("nemotron", nemo), ("earlybird", eb)]
        },
        "forecasts": forecasts(reference, predictions) if eb["nextWordGuesses"] else {},
        "provisionalCountDecreases": dropped,
        "budgets": {},
    }
    with path.with_suffix(".pairs.csv").open("w", newline="") as fp:
        writer = None
        for budget in BUDGETS:
            methods_out, rows = {}, {}
            for key, events in methods.items():
                data, details = score(reference, events, budget)
                if key == "nemotron":
                    assert data["player"] == orig[str(budget)]["nemotron"]
                if key in ("nemotron", "earlybird", "guessAny", "guess50"):
                    data["sensitivity"] = {}
                    for overhead in [0, 20]:
                        synthetic = [dict(a, ready=a["heard"] + overhead) for a in events]
                        alt, _ = score(reference, synthetic, budget)
                        data["sensitivity"][overhead] = {
                            k: alt["matching"][k]
                            for k in ("full", "accepted", "byStart", "byFirst")
                        }
                methods_out[key] = data
                rows[key] = details
                m, p = data["matching"], data["player"]
                print(
                    budget,
                    key,
                    "ready / strict / first",
                    m["byStart"],
                    m["full"],
                    m["accepted"],
                    "player",
                    p["full"],
                    p["tailCovered"],
                    "control ms",
                    p["controlMS"],
                    "matched",
                    m["matched"],
                    "of",
                    p["alerts"],
                    "latency",
                    m["readyMS"],
                )
            for pair in zip(*rows.values(), strict=True):
                shared = ("recording", "clip", "word", "label", "start", "end", "first", "agrees")
                row = dict(bufferMS=budget, **{k: pair[0][k] for k in shared})
                for method, data in zip(rows.keys(), pair, strict=True):
                    row.update({method + "_" + k: v for k, v in data.items() if k not in shared})
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            report["budgets"][budget] = {
                "methods": methods_out,
                "paired": differences(rows["earlybird"], rows["nemotron"]),
            }
    path.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, nargs="?", default=RUN / "test-earlybird.json")
    parser.add_argument("--track", choices=("test", "mix"), default="test")
    args = parser.parse_args()
    compare(args.trace, args.track)
