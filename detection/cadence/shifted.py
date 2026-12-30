"""Stress the full acoustic path after inserting 20, 40 or 60 ms of actual silence."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..earlybird_corpus import pcm
from ..nemotune.predict import batches
from ..recovery.budget import archived
from ..recovery.evaluate import differences
from ..recovery.grading import Corpus
from .artifacts import LOCK, locked
from .evaluate import GRIDS, RESULT, artifact
from .front import dequantize, front, quantize
from .offsets import subset
from .paths import BUDGETS, OUT, ROOT, digest, publish, read, write
from .policy import predict
from .predict import folder, hidden, inputs, load, margins, source
from .score import Playback, scenario

SHIFTS = (20, 40, 60)
FOLDER = ROOT / "shifted"
REPORT = OUT / "shifted.json"


def primary():
    settings = {(c["ms"], c["hop"]): c for c in locked()["settings"] if c["tier"] == "primary"}
    names = {c["name"] for c in settings.values()}
    if len(names) != 1 or len(settings) != 6:
        raise ValueError("This aligned replay requires one shared primary checkpoint")
    return names.pop(), settings


def info():
    name, _ = primary()
    index, sizes, order, signature = source("test", name)
    marker = folder("test", name) / "complete.json"
    assert read(marker)["source"] == signature
    stamp = {
        "lock": digest(LOCK),
        "base": digest(marker),
        "program": digest(Path(__file__)),
        "plan": digest(Path("docs/CADENCE20_SHIFT_CHECK.md")),
        "name": name,
    }
    return stamp, index, sizes, order


def shifted_mel(net, waves, n):
    """All shifted versions have at least 20 ms of genuine zero padding on the left."""
    import mlx.core as mx

    from ..nemotron import mel

    x = mx.concatenate([mel(net, np.pad(w, (960, 0)), n + 1) for w in waves])
    return mx.stack([x[:, k : k + 8 * n] for k in (4, 2, 0)], axis=0)


def preflight(net, params):
    import mlx.core as mx

    from ..nemotron import mel

    rng = np.random.default_rng(231)
    waves = [rng.random(11971, dtype=np.float32) * 0.3, rng.random(12543, dtype=np.float32) * 0.24]
    n = 20
    batch = shifted_mel(net, waves, n)
    for j, shift in enumerate(SHIFTS):
        ref = mx.concatenate([mel(net, np.pad(w, (shift * 16, 0)), n) for w in waves])
        np.testing.assert_array_equal(np.asarray(ref), np.asarray(batch[j]))
    # Input frame counts stay constant. Only trailing padding is shortened.
    x = front(net, batch.reshape(6, 8 * n, 128), n)
    q = dequantize(*quantize(np.asarray(x)))
    assert q.shape == (6, 4 * n, 1024)
    h, s = hidden(net, mx.array(q))
    z = np.asarray(margins(params, h, s))
    assert z.shape == (6, 4 * n, 15, 5) and np.isfinite(z).all()
    print("Independent prepended waveforms produce identical mel frames", flush=True)


def capture(rest, limit):
    import mlx.core as mx

    start = time.monotonic()
    stamp, idx, sizes, order = info()
    rows = inputs("test")
    assert len(rows) == 10610
    assert all(n * 20 >= r["samples"] / 16 + 640 for n, r in zip(sizes, rows, strict=True))
    FOLDER.mkdir(exist_ok=True)
    pin = FOLDER / "inputs.json"
    if pin.exists():
        assert read(pin) == stamp
    else:
        write(pin, stamp)
    net, params = load(stamp["name"])
    preflight(net, params)
    done = total = 0
    hashes = {}
    publish(shift_active=1, shift_done=0, shift_total=len(order) * len(SHIFTS), shift_pct=0.0)
    for j in range(len(idx["parts"])):
        file = FOLDER / f"replay-{j:03d}.npy"
        ids = order[256 * j : 256 * (j + 1)]
        marker = file.with_suffix(".json")
        if not marker.is_file():
            cursor = 0
            chunks = []
            for _, valid in batches(sizes[ids], limit):
                count, ticks = valid.shape
                batch = ids[cursor : cursor + count]
                n = ticks // 4
                assert ticks == 4 * n and np.array_equal(valid.sum(axis=1), sizes[batch])
                waves = [pcm(rows[i]) for i in batch]
                m = shifted_mel(net, waves, n)
                v = front(net, m.reshape(3 * count, 8 * n, 128), n)
                x = dequantize(*quantize(np.asarray(v))).reshape(3, count, ticks, 1024)
                results = []
                for p in range(3):
                    fast, slow = hidden(net, mx.array(x[p]))
                    z = np.asarray(margins(params, fast, slow))[valid]
                    assert np.isfinite(z).all()
                    results.append(z)
                    if rest:
                        time.sleep(rest)
                chunks.append(np.stack(results))
                cursor += count
            assert cursor == len(ids)
            tmp = file.with_suffix(".partial")
            with tmp.open("wb") as fp:
                np.save(fp, np.concatenate(chunks, axis=1), allow_pickle=False)
            tmp.replace(file)
            write(marker, {"sha": digest(file)})
        hashes[file.name] = read(marker)["sha"]
        assert digest(file) == hashes[file.name]
        done += len(ids)
        total += int(sizes[ids].sum())
        elapsed = time.monotonic() - start
        pct = total / idx["frames"]
        publish(shift_done=done * 3, shift_pct=pct, shift_left=elapsed * (1 - pct) / pct)
        print(
            "Shifted",
            done,
            len(order),
            round(pct * 100, 1),
            "% frames",
            round(elapsed, 1),
            "s",
            round(mx.get_peak_memory() / 1e9, 2),
            "GB",
            flush=True,
        )
    assert done == 10610 and total == idx["frames"]
    write(
        FOLDER / "complete.json",
        {"input": stamp, "hashes": hashes, "seconds": time.monotonic() - start},
    )
    publish(shift_active=0, shift_done=done * 3, shift_left=0.0)


def scores(p):
    assert p in SHIFTS
    stamp, idx, sizes, order = info()
    stored = read(FOLDER / "complete.json")
    assert stored["input"] == stamp
    z = np.empty((idx["frames"], 15, 5), np.float32)
    off = sizes.cumsum() - sizes
    seen = np.zeros(len(order), bool)
    for j in range(len(idx["parts"])):
        path = FOLDER / f"replay-{j:03d}.npy"
        assert digest(path) == stored["hashes"][path.name]
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        assert a.shape[0] == 3
        arr = a[SHIFTS.index(p)]
        cursor = 0
        for i in order[256 * j : 256 * (j + 1)]:
            assert not seen[i]
            z[off[i] : off[i] + sizes[i]] = arr[cursor : cursor + sizes[i]]
            cursor += sizes[i]
            seen[i] = True
        assert cursor == len(arr)
    assert seen.all() and np.isfinite(z).all()
    return z


def translate(d, delta):
    assert delta in SHIFTS
    rows = []
    for row in d.rows:
        q = dict(row)
        q["samples"] += delta * 16
        q["times"] = [[a + delta, b + delta] for a, b in row["times"]]
        rows.append(q)
    d.rows = rows
    d.words = {
        i: [(c, a + delta, b + delta, p + delta) for c, a, b, p in w] for i, w in d.words.items()
    }
    d.marks = {i: [None if p is None else p + delta for p in w] for i, w in d.marks.items()}
    return d


def summarize(records):
    assert len(records) == 4
    bits = np.asarray([[w["accepted"] for w in r["words"]] for r in records])
    assert bits.shape == (4, 938)
    bins = np.bincount(bits.sum(0), minlength=5).tolist()
    return {
        "counts": bins,
        "all": bins[4],
        "some": sum(bins[1:4]),
        "none": bins[0],
        "alerts": [subset(r["stats"]) for r in records],
    }


def grade():
    assert read(RESULT)["lock"] == digest(LOCK)
    name, settings = primary()
    base = Corpus("test")
    w = scenario(base.lens, archived(base) + 1.0)
    storage = {}
    for grid in GRIDS:
        for ms in BUDGETS:
            for tag in ("fast", "thin", "slow"):
                storage[grid, ms, tag] = [read(artifact(grid, ms, tag + "-primary"))]
    for phase in SHIFTS:
        z = scores(phase)
        clocks = {hop: translate(Playback("test", z, hop), phase) for hop in (20, 80)}
        for ms in BUDGETS:
            for tag, hop, thin in (("fast", 20, False), ("thin", 20, True), ("slow", 80, False)):
                cfg = settings[ms, hop]
                signals = predict(clocks[hop], cfg, thin)
                h = 80 if thin else hop
                d = clocks[h]
                for grid in GRIDS:
                    rec = d.playback(
                        signals,
                        ms,
                        cfg["extension"],
                        w[:: h // 20],
                        details=True,
                        check=grid == 20,
                        grid=grid,
                    )
                    dest = storage[grid, ms, tag]
                    assert rec["stats"]["n"] == 938
                    for a, b in zip(dest[0]["words"], rec["words"], strict=True):
                        assert all(a[k] == b[k] for k in ("clip", "index", "label", "word"))
                        assert all(a[k] + phase == b[k] for k in ("a", "b", "p"))
                    dest.append(rec)
                    if tag == "fast":
                        print(
                            phase,
                            ms,
                            grid,
                            [
                                rec["stats"][k]
                                for k in ("accepted", "open", "ordinary", "confusable")
                            ],
                            flush=True,
                        )
        del d, z, clocks
    results = {}
    for grid in GRIDS:
        group = results[grid] = {}
        for ms in BUDGETS:
            data = group[ms] = {
                k: summarize(storage[grid, ms, k]) for k in ("fast", "slow", "thin")
            }
            for tag in ("thin", "slow"):
                diffs = []
                for a, b in zip(storage[grid, ms, tag], storage[grid, ms, "fast"], strict=True):
                    diff = differences(a, b)
                    diffs.append(
                        {
                            k: diff[k]
                            for k in (
                                "netPass",
                                "addedPass",
                                "lostPass",
                                "ordinary",
                                "confusable",
                                "unmatched",
                                "within",
                            )
                        }
                    )
                data["vs" + tag] = diffs
    write(
        REPORT,
        {
            "source": digest(RESULT),
            "trace": digest(FOLDER / "complete.json"),
            "offsets": [0, *SHIFTS],
            "name": name,
            "results": results,
        },
    )
    publish(shift_scored=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("capture", "grade"))
    p.add_argument("--rest", type=float, default=0.060)
    p.add_argument("--limit", type=int, default=3840)
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.rest, args.limit)
    else:
        grade()
