"""Adapt the final two speech layers from actual causal waveforms at low memory use."""

import argparse
import math
import time

import mlx.core as mx
import numpy as np

from .bird_batch import batched, margins
from .bird_data import PILOT, WEIGHTS, progress, read
from .bird_encoder import encode, load_weights
from .bird_features import Features
from .bird_opt import (
    MULTIPLIER,
    accumulate,
    gradient,
    parameters,
    schedule,
    step,
    suffix_outputs,
    unpack,
)
from .bird_package import save_encoder
from .bird_policy import Development
from .earlybird_corpus import digest, pcm, write
from .earlybird_stream import block_stream


def batches(data, size, seed):
    """A training batch and its exact matching prefix labels always share the same clock."""
    assert data.split in ("train", "dev")
    order = []
    done = np.zeros(len(data.rows), bool)
    rng = np.random.default_rng(seed)
    for k in [32, 48, 64, 80, 96, 112, 128, 160, 192, 240, 320]:
        group = np.flatnonzero((~done) & (data.lens <= k))
        rng.shuffle(group)
        b = max(1, size // k)
        for i in range(0, len(group), b):
            order.append((group[i : i + b], b, k))
        done[group] = True
    assert done.all()
    rng.shuffle(order)
    return order


def raw_batch(data, spec, labels=None):
    ids, b, k = spec
    x = np.zeros((b, k, 1280), "f")
    y = np.full((b, k, 8), -100, "i") if labels is not None else None
    count = 0
    for j, i in enumerate(ids):
        key, n, phase = data.meta[i]
        assert key == data.rows[i]["id"]
        x[j] = block_stream(pcm(data.rows[i]), k, phase)
        if labels is not None:
            offset = data.offsets[i]
            y[j, :n] = labels[offset : offset + n]
        count += n
    return x, y, count


def eval_dev(data, weights, head, rest, notify):
    assert data.split == "dev"
    out = np.full((data.ticks, 8, 5), np.nan, "f")
    fn = mx.compile(lambda x: batched(weights, head, x))
    plan = batches(data, 384, 243)
    for j, spec in enumerate(plan, 1):
        x, _, _ = raw_batch(data, spec)
        y = np.asarray(fn(mx.array(x)))
        for k, i in enumerate(spec[0]):
            off, n = data.offsets[i], data.lens[i]
            out[off : off + n] = y[k, :n]
        if j % 40 == 0 or j == len(plan):
            notify(j, len(plan))
        if rest:
            time.sleep(rest)
    assert np.isfinite(out).all()
    return out


def smoke(run):
    """Before using any GPU budget check the split network, gradients and optimizer."""
    mx.random.seed(3751)
    data = Features("train", partial=2)
    weights = load_weights()
    path = WEIGHTS / f"run-{run:02d}.npz"
    p, constants = parameters(weights, path)
    head, _ = unpack(p, constants)
    labels = np.concatenate(data.true)
    grad = gradient(constants)
    specs = batches(data, 192, 121)
    ms = {k: mx.zeros_like(v) for k, v in p.items()}
    vs = ms
    initial = p
    start = time.monotonic()
    for j in range(20):
        x, y, count = raw_batch(data, specs[j % len(specs)], labels)
        raw = mx.array(x)
        z, low = encode(weights, raw, until=4)
        if j == 0:
            reference = batched(weights, head, raw)
            split = margins(suffix_outputs(p, constants, z, low))
            delta = float(mx.abs(split - reference).max())
            print("Split error", delta, flush=True)
            assert delta < 1e-4
        loss, g = grad(p, z, low, mx.array(y))
        if j == 0:
            sums = g
        else:
            sums = accumulate(sums, g)
        if j % 2:
            p, ms, vs, norm = step(
                p,
                ms,
                vs,
                sums,
                mx.array(2.0 * count),
                mx.array(float(j // 2 + 1)),
                mx.array(1e-5),
                mx.array(4e-5),
            )
            sums = {k: mx.zeros_like(v) for k, v in p.items()}
            mx.eval(p, ms, vs, norm)
            print(
                "Batch",
                j + 1,
                "loss",
                round(float(loss) / MULTIPLIER, 5),
                "norm",
                round(float(norm), 4),
                "peak MiB",
                mx.get_peak_memory() // 2**20,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
            assert math.isfinite(float(norm)) and 0 < float(norm) < 1e4
        mx.eval(sums, loss)
    changes = {
        key: float(mx.abs(p[key] - initial[key]).max())
        for key in ("tail4.qkv", "tail5.proj", "project.weight")
    }
    print("Updates", changes, flush=True)
    assert all(0 < v < 0.005 for v in changes.values())


def checkpoint(folder, params, m, v, info):
    # Keep the previous resume point valid until both files are written.
    key = info["snapshot"] % 2
    dest = folder / f"resume-{key}.npz"
    tmp = dest.with_suffix(".partial")
    values = {
        f"{name}:{k}": np.asarray(a)
        for name, group in zip("pmv", [params, m, v], strict=True)
        for k, a in group.items()
    }
    with tmp.open("wb") as f:
        np.savez(f, **values)
    tmp.replace(dest)
    write(folder / "resume.json", {**info, "file": dest.name, "digest": digest(dest)})


def resume(folder, settings):
    status = read(folder / "resume.json")
    assert status["settings"] == settings
    dest = folder / status["file"]
    assert digest(dest) == status["digest"]
    with np.load(dest, allow_pickle=False) as values:
        state = [
            {k.split(":", 1)[1]: mx.array(values[k]) for k in values if k.startswith(key + ":")}
            for key in "pmv"
        ]
    mx.eval(state)
    return status, state


def export(folder, run, base, weights, head, best, outputs):
    data = save_encoder(weights, WEIGHTS / f"speech-{run:02d}.npz")
    path = WEIGHTS / f"run-{run:02d}.npz"
    np.savez(path, **{k: np.asarray(v) for k, v in head.items()})
    source = read(WEIGHTS / f"candidate-{base:02d}.json")
    cfg = {
        **source,
        **data,
        "run": run,
        "base": base,
        "head": path.name,
        "sha256": digest(path),
        "epoch": best["epoch"],
        "rule": best["rule"],
    }
    write(WEIGHTS / f"candidate-{run:02d}.json", cfg)
    np.save(folder / "dev.npy", outputs, allow_pickle=False)
    write(
        folder / "best.json",
        {
            "best": best,
            "digest": digest(path),
            "dev": digest(folder / "dev.npy"),
            "encoder": data["encoder_sha256"],
        },
    )


def fit(args):
    run = args.run
    assert run > args.base and args.epochs > 0
    folder = PILOT / f"run-{run:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    base = read(WEIGHTS / f"candidate-{args.base:02d}.json")
    assert "base" not in base and digest(WEIGHTS / base["head"]) == base["sha256"]
    print("Preparing raw training audio", args, flush=True)
    train = Features("train", verify=False)
    dev = Features("dev", verify=False)
    assert not {r["speaker"] for r in train.rows}.intersection(r["speaker"] for r in dev.rows)
    stats = Development(dev)
    settings = {
        "config": {**vars(args), "kind": "tuned"},
        "base": base,
        "train": train.source,
        "dev": dev.source,
    }
    if (folder / "settings.json").exists():
        assert read(folder / "settings.json") == settings
    else:
        write(folder / "settings.json", settings)
    weights = load_weights()
    p, constants = parameters(weights, WEIGHTS / base["head"])
    print(
        "Trainable",
        sum(v.size for v in p.values()),
        "speech",
        sum(v.size for k, v in p.items() if k.startswith("tail")),
        flush=True,
    )
    grad = gradient(constants, args.drop)
    stem = mx.compile(lambda x: encode(weights, x, until=4))
    history = []
    best = None
    snapshot = 0
    epoch = 1
    resume_at = 0
    updates = 0
    training_loss = 0
    ticks = 0
    if (folder / "resume.json").exists():
        status, (p, m, v) = resume(folder, settings)
        history = status["history"]
        best = status["best"]
        snapshot = status["snapshot"]
        epoch = status["epoch"]
        resume_at = status["batch"]
        updates = status["updates"]
        training_loss = status["loss"]
        ticks = status["ticks"]
    else:
        m = {k: mx.zeros_like(value) for k, value in p.items()}
        v = m
    first_epoch = epoch
    start = time.monotonic()
    zeros = {k: mx.zeros_like(value) for k, value in p.items()}
    mx.eval(zeros, m, v, p)
    peak = 0
    for epoch in range(first_epoch, args.epochs + 1):
        plan = batches(train, args.batch, args.seed + epoch)
        count = len(plan)
        clock = time.monotonic()
        if epoch == first_epoch:
            initial = (epoch - 1) * count + resume_at
        # Each clip has the same list of source words. Its prediction clock can move.
        from .bird_data import phones
        from .bird_features import labels

        boundaries = phones("train", train.rows)
        phases = np.random.default_rng(args.seed + 221 * epoch).choice(
            [20, 40, 60, 80], len(train.rows), p=[0.5, 1 / 6, 1 / 6, 1 / 6]
        )
        train.meta = [
            (key, n, int(phase)) for (key, n, _), phase in zip(train.meta, phases, strict=True)
        ]
        train_labels = np.concatenate(
            [
                labels(r, n, phase, boundaries.get(key, []))
                for r, (key, n, phase) in zip(train.rows, train.meta, strict=True)
            ]
        )
        assert len(train_labels) == train.ticks
        sums = zeros
        accumulated = 0
        batch_loss = mx.array(0.0)
        print("Epoch", epoch, "batches", count, "resume", resume_at, flush=True)
        for j, spec in enumerate(plan, 1):
            if j <= resume_at:
                continue
            x, y, n = raw_batch(train, spec, train_labels)
            z, low = stem(mx.array(x))
            mx.random.seed(args.seed + epoch * 100000 + j)
            loss, g = grad(p, z, low, mx.array(y))
            sums = accumulate(sums, g)
            batch_loss = batch_loss + loss
            accumulated += n
            if accumulated >= args.accumulate or j == count:
                updates += 1
                frac = ((epoch - 1) + j / count) / args.epochs
                lr = schedule(frac)
                p, m, v, norm = step(
                    p,
                    m,
                    v,
                    sums,
                    mx.array(float(accumulated)),
                    mx.array(float(updates)),
                    mx.array(args.lr * lr),
                    mx.array(args.head_lr * lr),
                )
                mx.eval(p, m, v, norm, batch_loss)
                if not math.isfinite(float(norm)) or not math.isfinite(float(batch_loss)):
                    raise ValueError("Nonfinite optimizer state")
                training_loss += float(batch_loss) * (256 / MULTIPLIER)
                ticks += accumulated
                batch_loss = mx.array(0.0)
                sums = zeros
                accumulated = 0
                if updates % 160 == 0 or j == count:
                    snapshot += 1
                    checkpoint(
                        folder,
                        p,
                        m,
                        v,
                        {
                            "settings": settings,
                            "snapshot": snapshot,
                            "history": history,
                            "best": best,
                            "epoch": epoch,
                            "batch": j,
                            "ticks": ticks,
                            "loss": training_loss,
                            "updates": updates,
                        },
                    )
            else:
                mx.eval(sums, batch_loss)
            peak = max(peak, mx.get_peak_memory() / 2**20)
            if args.rest:
                time.sleep(args.rest)
            if j == 1 or j % 32 == 0 or j == count:
                avg = training_loss / max(ticks, 1)
                progress(
                    12,
                    (epoch - 1) * count + j,
                    count * args.epochs,
                    start,
                    initial,
                    run=run,
                    kind=4,
                    epoch=epoch,
                    epochs=args.epochs,
                    batch=j,
                    batches=count,
                    loss=avg,
                    peak=peak,
                    updates=updates,
                    devcheck=0,
                )
                if j == 1 or j % 256 == 0 or j == count:
                    print(
                        "Training",
                        epoch,
                        j,
                        count,
                        "updates",
                        updates,
                        "loss",
                        round(avg, 6),
                        "peak MiB",
                        round(peak),
                        "seconds",
                        round(time.monotonic() - clock, 1),
                        flush=True,
                    )
        assert ticks == train.ticks
        head, suffix = unpack(p, constants)
        tuned = (weights[0], weights[1][:4] + suffix)
        train_seconds = time.monotonic() - clock
        t0 = time.monotonic()
        print("Checking development clips", flush=True)

        def notify(j, total, epoch=epoch, t0=t0, peak=peak):
            progress(
                12,
                j,
                total,
                t0,
                run=run,
                kind=4,
                epoch=epoch,
                epochs=args.epochs,
                batch=j,
                batches=total,
                peak=peak,
                devcheck=1,
            )

        preds = eval_dev(dev, tuned, head, args.rest, notify)
        selected = stats.select(preds, "tuned")
        write(folder / f"epoch-{epoch:02d}.json", selected)
        item = {
            "epoch": epoch,
            "loss": training_loss / ticks,
            "seconds": time.monotonic() - clock,
            "train": train_seconds,
            "dev": time.monotonic() - t0,
            "peakMiB": peak,
            **max(selected, key=lambda r: r["score"]),
        }
        history.append(item)
        if best is None or item["score"] > best["score"]:
            best = item
            export(folder, run, args.base, tuned, head, best, preds)
        print("Dev", epoch, item, "best epoch", best["epoch"], flush=True)
        write(folder / "history.json", history)
        metrics = {
            f"r{run}_{k}": best["metrics"][k]
            for k in ["100", "250", "500", "fp", "matched", "confusable", "missedMS"]
        }
        metrics.update({f"r{run}_epoch": best["epoch"], f"r{run}_variant": 4})
        progress(
            12,
            epoch * count,
            count * args.epochs,
            start,
            initial,
            run=run,
            kind=4,
            epoch=epoch,
            epochs=args.epochs,
            batch=count,
            batches=count,
            loss=item["loss"],
            peak=peak,
            updates=updates,
            runs=run,
            dev_n=best["metrics"]["n"],
            devcheck=0,
            **metrics,
        )
        resume_at, ticks, training_loss = 0, 0, 0
        snapshot += 1
        checkpoint(
            folder,
            p,
            m,
            v,
            {
                "settings": settings,
                "snapshot": snapshot,
                "history": history,
                "best": best,
                "epoch": epoch + 1,
                "batch": 0,
                "ticks": 0,
                "loss": 0,
                "updates": updates,
            },
        )
        del preds
    print("Final", best, flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--base", type=int, default=1)
    pa.add_argument("--smoke", action="store_true")
    pa.add_argument("--run", type=int, default=5)
    pa.add_argument("--epochs", type=int, default=2)
    pa.add_argument("--batch", type=int, default=256)
    pa.add_argument("--accumulate", type=int, default=1280)
    pa.add_argument("--lr", type=float, default=1.8e-5)
    pa.add_argument("--head-lr", type=float, default=6e-5)
    pa.add_argument("--drop", type=float, default=0.20)
    pa.add_argument("--seed", type=int, default=8831)
    pa.add_argument("--rest", type=float, default=0.004)
    args = pa.parse_args()
    mx.set_cache_limit(128 * 2**20)
    if args.smoke:
        smoke(args.base)
    else:
        fit(args)
