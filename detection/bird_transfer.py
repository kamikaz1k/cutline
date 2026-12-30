"""Additional speech corpora. Locked weights, fixed 8 ms cost, no model selection."""

import argparse
import hashlib
import time
from collections import Counter

import numpy as np

from .bird_data import BUDGETS, PILOT, WEIGHTS, read
from .bird_end import grade, merged, reach
from .bird_policy import suppress, values
from .earlybird_corpus import NEMO, digest, write
from .earlybird_stream import block_stream
from .field import recordings, wave
from .tokens import steps

SETS = ("interviews", "cv-adapt", "calls", "libri")
OUT = PILOT / "transfer"
COST = 8
# Six blocks each look back at most 18 positions, 4 positions per tick. The
# convolutional front end and two temporal head layers need fewer than ten
# additional ticks. Retain a full 80 ticks and compare overlapping predictions.
SIZE, HISTORY = 320, 80


def read_rows(name):
    from .replay import order_hash

    assert name in SETS
    rows = recordings(name)
    order = order_hash(rows)
    assert read(NEMO.parent / name / "inputs.json")["order"] == order
    # Unlike the podcast manifest, the field sets identify shared recordings
    # by audio path. The independent word scorer takes this ID for every target.
    for row in rows:
        row["recording"] = str(row["path"])
    return rows, order


def pcm(row):
    audio = wave(row)
    assert steps(row["samples"]) == steps(len(audio))
    assert audio.dtype == np.float32 and np.isfinite(audio).all()
    return audio


def phone_data(name):
    from importlib.metadata import version

    from pocketsphinx import Decoder

    from .phone_alignment import SETTINGS, isolate

    rows, order = read_rows(name)
    assert version("pocketsphinx") == "5.1.1"
    decoder = Decoder(**SETTINGS)
    out, counts, hashes = {}, {}, {}
    for r in rows:
        if not r["times"]:
            continue
        audio = pcm(r)
        raw = (audio * 32768).clip(-32768, 32767).astype("<i2")
        key = r["id"]
        hashes[key] = hashlib.sha256(raw.tobytes()).hexdigest()
        out[key] = []
        for word, (a, b) in zip(r["words"], r["times"], strict=True):
            result, reason = isolate(decoder, raw, word, a, b)
            out[key].append(result)
            counts[reason] = counts.get(reason, 0) + 1
    dest = OUT / f"{name}-phones.json"
    data = {"order": order, "counts": counts, "times": out, "audio": hashes}
    if dest.exists():
        assert read(dest) == data
    else:
        write(dest, data)
    print(name, len(rows), counts, flush=True)


def overlapping(raw, infer):
    """Reuse the complete causal history for every emitted step of long recordings."""
    assert len(raw) > 0
    got = []
    previous = None
    pos = 0
    gap = 0.0
    while pos < len(raw):
        start = 0 if not pos else pos - HISTORY
        block = raw[start : start + SIZE]
        frame = np.zeros((1, SIZE, 1280), "f")
        frame[0, : len(block)] = block
        scores = infer(frame)[0, : len(block)].copy()
        if previous is not None:
            # Compare the last 16 ticks observed twice after at least 64 ticks of context.
            gap = max(gap, float(np.max(abs(scores[HISTORY - 16 : HISTORY] - previous[-16:]))))
        got.append(scores[pos - start :])
        previous = scores
        pos = start + len(block)
    result = np.concatenate(got)
    assert len(result) == len(raw) and np.isfinite(result).all()
    return result, gap


def inference(name, model, delay=0.012):
    import mlx.core as mx

    from .bird_batch import batched

    cfg = WEIGHTS / "detector.json"
    rows, order = read_rows(name)
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / "margins.npy"
    meta = folder / "receipt.json"
    if meta.exists():
        info = read(meta)
        assert (
            info["order"] == order
            and info["config"] == digest(cfg)
            and info["margins"] == digest(dst)
        )
        return
    hashes = read(OUT / f"{name}-phones.json")["audio"]

    def source(row):
        x = pcm(row)
        if row["id"] in hashes:
            raw = (x * 32768).clip(-32768, 32767).astype("<i2")
            assert hashlib.sha256(raw.tobytes()).hexdigest() == hashes[row["id"]]
        return x

    graph = mx.compile(lambda x: batched(model.weights, model.head, x))

    def infer(x):
        scores = np.asarray(graph(mx.array(x)))
        if delay:
            time.sleep(delay)
        return scores

    lens = np.array([steps(r["samples"]) for r in rows])
    offset = np.cumsum(lens) - lens
    cache = np.lib.format.open_memmap(
        dst, mode="w+", dtype="float32", shape=(int(lens.sum()), 8, 5)
    )
    covered = np.zeros(len(rows), bool)
    now = time.monotonic()
    done = 0
    maximum = 0.0
    for k in [64, 96, 128, 160, 224, SIZE]:
        ids = np.flatnonzero((lens <= k) & ~covered)
        batch = max(1, SIZE // k)
        for i in range(0, len(ids), batch):
            group = ids[i : i + batch]
            raw = np.zeros((batch, k, 1280), np.float32)
            for j, r in enumerate(group):
                raw[j] = block_stream(source(rows[r]), k)
            results = infer(raw)
            for j, r in enumerate(group):
                cache[offset[r] : offset[r] + lens[r]] = results[j, : lens[r]]
                done += int(lens[r])
            covered[group] = True
            if i % (batch * 100) == 0:
                print(
                    name,
                    done,
                    "/",
                    int(lens.sum()),
                    round(time.monotonic() - now, 1),
                    "s",
                    flush=True,
                )
    for i in np.flatnonzero(~covered):
        z = block_stream(source(rows[i]), int(lens[i]))
        scores, diff = overlapping(z, infer)
        maximum = max(diff, maximum)
        cache[offset[i] : offset[i] + lens[i]] = scores
        done += len(scores)
        covered[i] = True
        if i % 5 == 0 or done == lens.sum():
            print(name, done, "/", int(lens.sum()), "overlap", maximum, flush=True)
    assert done == lens.sum() and covered.all() and np.isfinite(cache).all()
    cache.flush()
    del cache
    assert maximum < 1e-4, maximum
    write(
        meta,
        {
            "order": order,
            "config": digest(cfg),
            "margins": digest(dst),
            "ticks": done,
            "maxOverlapError": maximum,
        },
    )
    print(
        name,
        done,
        "done",
        round(time.monotonic() - now, 1),
        "s",
        "peak",
        round(mx.get_peak_memory() / 2**20),
        "MiB",
        flush=True,
    )


def subgroups(name, pairs, events):
    """Describe uneven word counts and the influence of the largest interview."""
    groups = Counter(p["recording"] for p in pairs)
    edits = {
        key: merged((reach(t, 250, COST), t + 240) for _, t in alerts)
        for key, alerts in events.items()
        if alerts
    }

    def describe(selected):
        return {
            "n": len(selected),
            "matched": sum(p["matched"] for p in selected),
            "accepted": sum(p["accepted"] for p in selected),
            "open": sum(
                not any(a < p["end"] and b > p["start"] for a, b in edits.get(p["clip"], []))
                for p in selected
            ),
        }

    out = {}
    for word in sorted({p["word"] for p in pairs}):
        out[word] = describe([p for p in pairs if p["word"] == word])
    answer = {"words": out, "sources": len(groups)}
    if name == "interviews":
        major, size = groups.most_common(1)[0]
        assert size == 109 and len(pairs) == 172
        answer["withoutLargest"] = describe([p for p in pairs if p["recording"] != major])
    return answer


def evaluate(name):
    from .audit_replay import records
    from .earlybird_metrics import targets
    from .score import pair

    rows, order = read_rows(name)
    folder = OUT / name
    info = read(folder / "receipt.json")
    cfg = WEIGHTS / "detector.json"
    data = read(cfg)
    assert data == read(PILOT / "serial/detector.json")
    assert digest(cfg) == info["config"]
    marks = read(OUT / f"{name}-phones.json")
    assert marks["order"] == order == info["order"]
    assert info["margins"] == digest(folder / "margins.npy")
    margins = np.load(folder / "margins.npy", allow_pickle=False, mmap_mode="r")
    original, _, _, _ = records(NEMO.parent / name, rows)
    reference = {i: r["events"]["stagedtext"] for i, r in enumerate(original)}
    lens = np.array([steps(r["samples"]) for r in rows])
    assert len(margins) == lens.sum() == info["ticks"]
    offsets = np.cumsum(lens) - lens
    owner = np.repeat(np.arange(len(rows)), lens)
    val, labels = values(margins, offsets, data["rule"])
    alerts = suppress(np.flatnonzero(val >= data["rule"]["threshold"]), labels, owner, offsets)
    hours = sum(r["samples"] for r in rows if r["kind"] == "ordinary") / 57600000
    result = {
        "name": name,
        "order": order,
        "meta": info,
        "cost": COST,
        "hours": hours,
        "clips": len(rows),
        "targets": sum(len(r["times"]) for r in rows),
        "phones": marks["counts"],
    }
    for key, hits in [("early", alerts), ("nemo", reference)]:
        charges = {i: {t: COST for _, t in ev} for i, ev in hits.items()}
        scores = grade(rows, marks["times"], hits, {}, 240, times=charges)
        links = {k: [[t, None] for t in seq] for k, seq in marks["times"].items()}
        byid = {r["id"]: hits.get(i, []) for i, r in enumerate(rows)}
        detail = None
        for ms in BUDGETS:
            pairs = targets(rows, links, byid, {}, ms, fixed=COST)
            for metric in ("full", "accepted"):
                assert scores[ms][metric] == sum(p[metric] for p in pairs)
            assert scores[ms]["n"] == len(pairs) == result["targets"]
            if ms == 250:
                detail = subgroups(name, pairs, byid)
                assert scores[ms]["playOpen"] == sum(x["open"] for x in detail["words"].values())
        assert detail is not None
        alarms = sum(len(hits.get(i, [])) for i, r in enumerate(rows) if r["kind"] == "ordinary")
        matches = sum(len(pair(r, hits.get(i, []))) for i, r in enumerate(rows))
        assert matches == sum(x["matched"] for x in detail["words"].values())
        result[key] = {
            "scores": scores,
            "clean": alarms,
            "fp": alarms / hours,
            "matches": matches,
            "detail250": detail,
        }
        print(
            name,
            key,
            "words",
            result["targets"],
            "matched",
            matches,
            "alarms",
            alarms,
            round(alarms / hours, 2),
            [(scores[ms]["full"], scores[ms]["accepted"]) for ms in BUDGETS],
            flush=True,
        )
    write(folder / "report.json", result)
    return result


def publish_summary(reports):
    """Add numeric results as one unit, without changing the podcast study."""
    from matchbox.podcast_report import publish

    assert [r["name"] for r in reports] == list(SETS)
    counters = {}
    for row in reports:
        prefix = "pilot_other_" + row["name"].replace("-", "_") + "_"
        counters[prefix + "n"] = row["targets"]
        counters[prefix + "hours"] = row["hours"]
        for model in ("early", "nemo"):
            record = row[model]
            key = prefix + model + "_"
            counters[key + "fp"] = record["fp"]
            if row["targets"]:
                for metric in ("accepted", "playOpen"):
                    counters[key + metric] = record["scores"][250][metric]
    assert all(type(v) in (int, float) and np.isfinite(v) for v in counters.values())
    publish({"evaluation": counters}, merge="evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["align", "predict", "score"])
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--publish", action="store_true", help="Share aggregate scores locally")
    args = parser.parse_args()
    if args.publish and (args.step != "score" or args.datasets):
        parser.error("Use --publish with score and the complete evaluation set")
    OUT.mkdir(exist_ok=True, parents=True)
    scored = []
    if args.step == "predict":
        import mlx.core as mx

        from .bird_live import load_detector

        mx.set_cache_limit(96 * 2**20)
        cfg = WEIGHTS / "detector.json"
        assert read(cfg) == read(PILOT / "serial/detector.json")
        model = load_detector(cfg)
    for name in args.datasets or SETS:
        if name not in SETS:
            parser.error("Unknown corpus")
        if args.step == "align":
            phone_data(name)
        elif args.step == "score":
            scored.append(evaluate(name))
        else:
            inference(name, model)
    if args.publish:
        publish_summary(scored)


if __name__ == "__main__":
    main()
