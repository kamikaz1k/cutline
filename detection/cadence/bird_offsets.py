"""Additional frozen adaptive Earlybird replay for the sole improving joined delay."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..bird_policy import suppress, values
from ..earlybird_corpus import pcm
from ..recovery.grading import adaptive
from ..recovery.observations import clocks, inputs, metadata, setup, verify
from .artifacts import LOCK, locked
from .paths import ROOT, digest, publish, read, write
from .shifted import REPORT, SHIFTS

HOME = ROOT / "bird-offsets"
PLAN = Path("docs/CADENCE20_EARLYBIRD_CHECK.md")
PHASES = (0, *SHIFTS)
PART = 256
MARGIN = 1.0


def info():
    locked()
    rows = inputs("test")
    lengths, offsets = clocks(rows)
    assert len(rows) == 10610 and lengths.sum() == 710968
    assert all(n * 1280 - 1920 >= r["samples"] for n, r in zip(lengths, rows, strict=True))
    signature = {
        "lock": digest(LOCK),
        "study": digest(REPORT),
        "plan": digest(PLAN),
        "program": digest(Path(__file__)),
        "model": metadata("test", rows),
        "phases": list(PHASES),
    }
    return signature, rows, lengths, offsets


def batch(model, limit=512):
    import mlx.core as mx

    from ..bird_batch import batched

    run = mx.compile(lambda x: batched(model.weights, model.head, x))
    rng = np.random.default_rng(20261229)
    test = rng.normal(0, 0.3, (2, limit // 2, 1280)).astype("f")
    test[1, :111] = test[0, :111]
    m = np.asarray(run(mx.array(test)))
    assert m.shape == (2, limit // 2, 8, 5) and np.isfinite(m).all()
    np.testing.assert_array_equal(m[1, :111], m[0, :111])
    assert not np.array_equal(m[1, 111:], m[0, 111:])
    return run


def completed():
    """Read a completed run against its frozen worker, even after reader changes."""
    signature, _, lens, _ = info()
    archived = HOME / "capture.py"
    pin = read(HOME / "inputs.json")
    receipt = read(HOME / "batch.json")
    assert pin == receipt["source"] and pin == {**signature, "program": digest(archived)}
    keys = {f"part-{j:05d}.npy" for j in range(0, len(lens), PART)}
    assert set(receipt["hashes"]) == keys
    return receipt, lens


def capture(rest):
    if (HOME / "batch.json").exists():
        receipt, _ = completed()
        for key, sha in receipt["hashes"].items():
            assert digest(HOME / key) == sha
        print("Verified all", len(receipt["hashes"]), "stored Earlybird score shards")
        return

    import mlx.core as mx

    from ..bird_live import blocks

    signature, rows, lens, off = info()
    HOME.mkdir(exist_ok=True)
    archived = HOME / "capture.py"
    if not archived.exists():
        with archived.open("xb") as fp:
            fp.write(Path(__file__).read_bytes())
    assert digest(archived) == signature["program"]
    pin = HOME / "inputs.json"
    if pin.exists():
        assert read(pin) == signature
    else:
        write(pin, signature)
    model = setup()
    assert model.hop == 80
    run = batch(model)
    start = time.monotonic()
    total = 0
    hashes = {}
    publish(bird_shift=1, bird_shift_pct=0, bird_done=0, bird_size=len(rows) * 4)
    for step in range(0, len(lens), PART):
        end = min(len(lens), step + PART)
        ticks = int(lens[step:end].sum())
        target = HOME / f"part-{step:05d}.npy"
        receipt = target.with_suffix(".json")
        if not receipt.exists():
            result = np.empty((4, ticks, 8, 5), np.float32)
            seen = np.zeros((4, end - step), bool)
            pending = np.ones(end - step, bool)
            for n in (32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256):
                ids = np.flatnonzero(pending & (lens[step:end] <= n))
                pending[ids] = False
                jobs = [(i, p) for i in ids for p in range(4)]
                b = max(1, 512 // n)
                audio = {}
                for j in range(0, len(jobs), b):
                    picks = jobs[j : j + b]
                    raw = np.zeros((b, n, 1280), "f")
                    for k, (i, p) in enumerate(picks):
                        if i not in audio:
                            audio[i] = pcm(rows[i + step])
                        wave = audio[i]
                        raw[k] = blocks(np.pad(wave, (PHASES[p] * 16, 0)), n)
                        onset = 960 + 16 * PHASES[p]
                        assert np.array_equal(raw[k].ravel()[onset : onset + len(wave)], wave)
                    out = np.asarray(run(mx.array(raw)))
                    assert out.shape == (b, n, 8, 5) and np.isfinite(out).all()
                    for k, (i, p) in enumerate(picks):
                        u = off[i + step] - off[step]
                        size = lens[i + step]
                        result[p, u : u + size] = out[k, :size]
                        seen[p, i] = True
                    if rest:
                        time.sleep(rest)
            assert seen.all() and not pending.any()
            tmp = target.with_suffix(".partial")
            with tmp.open("wb") as fp:
                np.save(fp, result, allow_pickle=False)
            tmp.replace(target)
            write(receipt, {"sha": digest(target)})
        hashes[target.name] = digest(target)
        assert hashes[target.name] == read(receipt)["sha"]
        total += ticks
        pct = total / lens.sum()
        elapsed = time.monotonic() - start
        publish(
            bird_done=end * 4, bird_shift_pct=float(pct), bird_left=float(elapsed * (1 - pct) / pct)
        )
        if step % 1024 == 0 or end == len(lens):
            print(
                "Earlybird",
                end * 4,
                len(rows) * 4,
                round(pct * 100, 1),
                "%",
                round(elapsed, 1),
                "s",
                round(mx.get_peak_memory() / 1e6),
                "MB",
                flush=True,
            )
    assert total == 710968
    write(
        HOME / "batch.json",
        {"source": signature, "hashes": hashes, "seconds": time.monotonic() - start},
    )
    publish(bird_shift=0, bird_ready=1, bird_left=0)


def scores(phase):
    summary, lens = completed()
    chunks = []
    for j in range(0, len(lens), PART):
        path = HOME / f"part-{j:05d}.npy"
        assert digest(path) == summary["hashes"][path.name]
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        assert x.shape == (4, lens[j : j + PART].sum(), 8, 5)
        chunks.append(x[PHASES.index(phase)])
    m = np.concatenate(chunks)
    assert m.shape == (710968, 8, 5) and np.isfinite(m).all()
    return m


def alarms(m, off, lens):
    rule = adaptive(100)["rule"]
    v, c = values(m, off, rule)
    levels = np.maximum.reduceat(v, off)
    owners = np.repeat(np.arange(len(lens)), lens)
    events = suppress(np.flatnonzero(v >= rule["threshold"]), c, owners, off)
    return events, levels, v


def compare_zero(rows, off, lens):
    ref = verify("test", rows)["m"]
    data = scores(0)
    before, _, v0 = alarms(ref, off, lens)
    now, level, v1 = alarms(data, off, lens)
    errors = np.abs(v0 - v1)
    changes = [i for i in set(before) | set(now) if before.get(i) != now.get(i)]
    floor = adaptive(100)["rule"]["threshold"] - MARGIN
    assert all(level[i] >= floor for i in before)
    assert errors.max() < MARGIN
    return {
        "changed": len(changes),
        "raw": sum(map(len, now.values())),
        "historical": sum(map(len, before.values())),
        "max": float(errors.max()),
        "mean": float(errors.mean()),
        "count": len(v0),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rest", type=float, default=0.014)
    args = p.parse_args()
    capture(args.rest)
