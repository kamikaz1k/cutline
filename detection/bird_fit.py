"""Fit a causal Earlybird head from saved training prefixes. Development only."""

import argparse
import os
import time

import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_

from matchbox.podcast_report import write

from .bird_data import PILOT, WEIGHTS, progress
from .bird_features import Features
from .bird_head import TASKS, Detector, inference, objective
from .bird_policy import Development
from .earlybird_corpus import digest


def save(path, state):
    temp = path.with_suffix(".pending")
    torch.save(state, temp)
    os.replace(temp, path)


def load(path, device="cpu"):
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    net = Detector(**ckpt["model"])
    net.load_state_dict(ckpt["state"])
    return net.to(device).eval(), ckpt


def configure(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device == "mps":
        assert torch.backends.mps.is_available()
        torch.mps.set_per_process_memory_fraction(1950 * 2**20 / torch.mps.recommended_max_memory())
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.reset_peak_memory_stats()


def train(args):
    device = args.device
    configure(device)
    torch.manual_seed(args.seed)
    if device == "mps":
        torch.mps.manual_seed(args.seed)
    folder = PILOT / f"run-{args.run:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    dest = WEIGHTS / f"run-{args.run:02d}.pt"
    ckpt = folder / "resume.pt"
    print("Checking feature cache", args, flush=True)
    train = Features("train", verify=True)
    dev = Features("dev", verify=True)
    assert not {r["speaker"] for r in train.rows}.intersection(r["speaker"] for r in dev.rows)
    shifted = Features("train", "shift") if args.shift else None
    if shifted is not None:
        assert [(k, n) for k, n, _ in shifted.meta] == [(k, n) for k, n, _ in train.meta]
    stats = Development(dev)
    spec = {"width": args.width, "drop": args.dropout, "depth": args.depth}
    net = Detector(**spec)
    net.normalize(*train.statistics())
    net.to(device)
    print(
        "Fitted parameters",
        sum(p.numel() for p in net.parameters()),
        "train",
        train.ticks,
        "dev",
        dev.ticks,
        flush=True,
    )
    optimizer = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015)
    batches = len(train.items)
    total = batches * args.epochs
    sched = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total,
        pct_start=0.085,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    w = torch.tensor([1.0, 4.0, 5.0, 10.0, 14.0, 9.0], device=device)
    heads = torch.tensor(TASKS[args.kind], device=device)
    history = []
    best = None
    config = dict(vars(args))
    teacher = None
    if args.kind == "distill":
        from .bird_teacher import Teacher

        if args.shift:
            raise ValueError("Distillation requires original training prefixes")
        teacher = Teacher(train, device)
        config.update(teacher=teacher.source, kl=0.16)
    if ckpt.is_file():
        resume = torch.load(ckpt, weights_only=True, map_location="cpu")
        assert config == resume["config"] and train.source == resume["train"]
        history = resume["history"]
        best = resume["best"]
        net.load_state_dict(resume["state"])
        optimizer.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["schedule"])
        del resume
    elif dest.exists():
        raise ValueError("Choose a new run ID")
    write(
        folder / "settings.json",
        {"config": config, "train": train.source, "dev": dev.source, "model": spec},
    )
    t0 = time.monotonic()
    initial = len(history) * batches
    peak = 0

    def report(epoch, batch, loss):
        metrics = {
            "run": args.run,
            "epoch": epoch,
            "epochs": args.epochs,
            "batch": batch,
            "batches": batches,
            "peak": peak,
            "loss": loss,
            "kind": 6 if args.shift else list(TASKS).index(args.kind),
        }
        if best:
            m = best["metrics"]
            metrics.update(dev_n=m["n"], runs=args.run)
            for key in ["100", "250", "500", "fp", "matched", "confusable", "missedMS"]:
                metrics[f"r{args.run}_{key}"] = m[key]
            metrics[f"r{args.run}_epoch"] = best["epoch"]
            metrics[f"r{args.run}_variant"] = metrics["kind"]
        progress(6, (epoch - 1) * batches + batch, total, t0, initial, **metrics)

    for epoch in range(len(history) + 1, args.epochs + 1):
        t1 = time.monotonic()
        # A deterministic epoch seed also makes the resume point reproducible.
        rng = np.random.default_rng(args.seed + epoch)
        shifts = np.random.default_rng(args.seed + 90_000 + epoch)
        torch.manual_seed(args.seed + epoch)
        if device == "mps":
            torch.mps.manual_seed(args.seed + epoch)
        net.train()
        acc = 0.0
        report(epoch, 0, 0.0)
        for j, i in enumerate(rng.permutation(batches), 1):
            view = shifted if shifted and shifts.random() < 0.5 else train
            xx, yy, _, _ = view.batch(i)
            x = torch.from_numpy(xx).to(device)
            y = torch.from_numpy(yy).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            z = net(x)
            loss = objective(z, y, w, heads)
            if teacher:
                loss = loss + config["kl"] * teacher.loss(i, z, y)
            loss.backward()
            clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            sched.step()
            acc += loss.detach()
            del x, y, z, loss, xx, yy
            if j % 2 == 0 and device == "mps":
                torch.mps.synchronize()
                allocated = torch.mps.driver_allocated_memory() / 2**20
                peak = max(peak, allocated)
                if allocated > 1120:
                    torch.mps.empty_cache()
            if args.rest:
                time.sleep(args.rest)
            if j % 16 == 0 or j == batches:
                mean = float(acc) / j
                if device == "cuda":
                    peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
                if not np.isfinite(mean):
                    raise ValueError("Invalid training loss")
                report(epoch, j, mean)
                if j % 128 == 0 or j == batches:
                    print(
                        "epoch",
                        epoch,
                        "batch",
                        j,
                        batches,
                        "loss",
                        round(mean, 5),
                        "elapsed",
                        round(time.monotonic() - t1, 1),
                        "peak",
                        round(peak),
                        flush=True,
                    )
        t2 = time.monotonic()
        preds = inference(net, dev, device)
        t3 = time.monotonic()
        results = stats.select(preds, args.kind)
        selected = max(results, key=lambda r: r["score"])
        item = dict(
            epoch=epoch,
            loss=mean,
            seconds=time.monotonic() - t1,
            train=t2 - t1,
            dev=t3 - t2,
            gate=time.monotonic() - t3,
            peakMiB=peak,
            **selected,
        )
        history.append(item)
        write(folder / f"epoch-{epoch:02d}.json", results)
        if not best or selected["score"] > best["score"]:
            best = item
            save(
                dest,
                {
                    "model": spec,
                    "config": config,
                    "state": net.state_dict(),
                    "best": best,
                    "train": train.source,
                },
            )
            np.save(folder / "dev.npy", preds, allow_pickle=False)
        write(folder / "history.json", history)
        save(
            ckpt,
            {
                "config": config,
                "train": train.source,
                "state": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": sched.state_dict(),
                "history": history,
                "best": best,
            },
        )
        report(epoch, batches, mean)
        print(
            "Dev",
            epoch,
            item["metrics"],
            "best epoch",
            best["epoch"],
            "seconds",
            round(item["seconds"], 1),
            flush=True,
        )
    write(
        folder / "best.json",
        {"best": best, "digest": digest(dest), "dev": digest(folder / "dev.npy")},
    )
    print("Selected", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--kind", choices=list(TASKS), default="joint")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.17)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    p.add_argument("--seed", type=int, default=24611)
    p.add_argument("--rest", type=float, default=0.003)
    p.add_argument("--shift", action="store_true")
    train(p.parse_args())
