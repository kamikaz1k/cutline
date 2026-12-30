"""Re-score dense acoustic updates with an unchanged temporal classifier on dev."""

import argparse
import time
from types import SimpleNamespace

import numpy as np

from .bird_data import PILOT, WEIGHTS, progress, read
from .bird_features import Features
from .bird_policy import Development
from .earlybird_corpus import digest, pcm, write


def schedule(data, hop):
    assert data.split == "dev" and hop in (20, 40, 80)
    lens = (data.lens - 1) * (80 // hop) + 1
    return SimpleNamespace(
        rows=data.rows,
        split="dev",
        lens=lens,
        offsets=np.cumsum(lens) - lens,
        ticks=int(lens.sum()),
    )


def infer(data, det, hop, dst, rest=0.008):
    import mlx.core as mx

    from .bird_batch import batched
    from .bird_live import blocks

    f = mx.compile(lambda x: batched(det.weights, det.head, x))
    start = time.monotonic()
    ticks = 0
    total = data.ticks
    regular = np.lib.format.open_memmap(dst, mode="w+", dtype="float32", shape=(total, 8, 5))
    count = 0
    done = np.zeros(len(data.lens), dtype=bool)
    for k in [64, 96, 128, 160, 192, 256, 320, 384, 480, 640, 800, 960, 1280]:
        group = np.flatnonzero((~done) & (data.lens <= k))
        if not len(group):
            continue
        b = max(1, 384 // k)
        for at in range(0, len(group), b):
            take = group[at : at + b]
            x = np.zeros((b, k, hop * 16), "f")
            for j, i in enumerate(take):
                x[j] = blocks(pcm(data.rows[i]), k, hop)
            y = np.asarray(f(mx.array(x)))
            assert np.isfinite(y).all()
            for j, i in enumerate(take):
                n = data.lens[i]
                off = data.offsets[i]
                regular[off : off + n] = y[j, :n]
                ticks += int(n)
                done[i] = True
            count += 1
            if count % 50 == 0 or ticks == total:
                progress(14, ticks, total, start, hop=hop, batch=count)
                if count % 500 == 0 or ticks == total:
                    print(
                        hop,
                        ticks,
                        total,
                        round(time.monotonic() - start, 1),
                        "s",
                        round(mx.get_peak_memory() / 2**20),
                        "MiB",
                        flush=True,
                    )
            if rest:
                time.sleep(rest)
    assert ticks == total and done.all()
    regular.flush()


def study(run, hop):
    import mlx.core as mx

    from .bird_end import dev_study
    from .bird_live import load_detector

    mx.set_cache_limit(128 * 2**20)
    folder = PILOT / f"run-{run:02d}" / f"hop-{hop}"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = WEIGHTS / f"candidate-{run:02d}.json"
    info = read(cfg)
    data = schedule(Features("dev", verify=False), hop)
    path = folder / "dev.npy"
    receipt = folder / "receipt.json"
    if receipt.exists():
        assert read(receipt) == {"config": digest(cfg), "scores": digest(path)}
    else:
        infer(data, load_detector(cfg), hop, path)
        write(receipt, {"config": digest(cfg), "scores": digest(path)})
    pred = np.load(path, mmap_mode="r", allow_pickle=False)
    dev = Development(data, hop)
    assert pred.shape == (data.ticks, 8, 5)
    start = time.monotonic()

    def notify(i, n):
        if i % 4 == 0 or i == n:
            progress(7, i, n, start, hop=hop)

    scores = dev.select(pred, info["rule"]["kind"], True, (20, 48), notify=notify)
    direct = dev.grade(dev.events(pred, info["rule"]))
    write(folder / "original-threshold.json", direct)
    extras = {}
    for ms in (100, 250, 500):

        def merit(item, ms=ms):
            m = item["metrics"]
            return m[str(ms)] - 0.55 * m["confusable"] + 0.04 * m["matched"], item["score"]

        chosen = max((r for r in scores if r["limit"] == 20), key=merit)
        location = folder / f"delay{ms}_f20"
        location.mkdir(exist_ok=True)
        selected = dev_study(
            dev, data, dev.events(pred, chosen["rule"]), pred, chosen["metrics"], location
        )
        extras[ms] = {
            "rule": chosen["rule"],
            "metrics": chosen["metrics"],
            "adaptive": selected["selected"]["counts"][ms],
            "extension": selected["selected"]["rule"],
        }
    write(folder / "profiles.json", extras)
    out = {}
    for lim in [20, 48]:
        best = max((v for v in scores if v["limit"] == lim), key=lambda v: v["score"])
        events = dev.events(pred, best["rule"])
        out[str(lim)] = {**best, "cost20": dev.grade(events, 20)}
        print("Shorter update", hop, "ms", best, flush=True)
        if lim == 20:
            dev_study(dev, data, events, pred, best["metrics"], folder)
    write(folder / "selected.json", out)
    write(folder / "grid.json", scores)


def seal_cadence(hop):
    """Bind an additional clock to the exact checkpoint already selected for the 80 ms test."""
    assert hop in (20, 40)
    primary = WEIGHTS / "detector.json"
    cfg = read(primary)
    run = cfg["run"]
    folder = PILOT / f"run-{run:02d}" / f"hop-{hop}"
    assert read(folder / "receipt.json")["config"] == digest(WEIGHTS / f"candidate-{run:02d}.json")
    assert read(folder / "receipt.json")["scores"] == digest(folder / "dev.npy")
    selected = read(folder / "selected.json")["20"]
    edits = read(folder / "endings.json")
    assert edits["base"]["counts"]["250"]["accepted"] == selected["metrics"]["250"]
    assert selected["metrics"]["ordinary"] <= 20
    profiles = {}
    for ms, item in read(folder / "profiles.json").items():
        assert item["metrics"]["ordinary"] <= 20
        profiles[f"delay{ms}_f20"] = {
            "delay": int(ms),
            "limit": 20,
            "rule": item["rule"],
            "extension": item["extension"],
        }
    extended = {
        **cfg,
        "primary": digest(primary),
        "hop": hop,
        "rule": selected["rule"],
        "extension": edits["selected"]["rule"],
        "profiles": profiles,
        "reuse_mask": False,
    }
    dst = WEIGHTS / f"clock-{hop}.json"
    if dst.exists() and read(dst) != extended:
        raise ValueError("This schedule is already locked")
    write(dst, extended)
    print("Additional clock", hop, digest(dst), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("hop", type=int, choices=[20, 40, 80])
    a = p.parse_args()
    study(a.run, a.hop)
