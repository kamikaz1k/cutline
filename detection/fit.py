"""Fit small heads on frozen features. The test partition is never loaded here."""

import argparse
import json
from dataclasses import asdict
import time
import os
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_

from .states import Features
from .progress import report
from .corpus import ROOT, write, digest
from .gate import apply, calibration, rank
from .head import Head, losses, inference, unpack
from .score import display, measure, allowance

MODELS = Path("models/detection")


def setup(device):
    torch.set_num_threads(2)
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        recommended = torch.mps.recommended_max_memory()
        torch.mps.set_per_process_memory_fraction(min(1.0, 3072 * 2**20 / recommended))


def safe_save(dest, value):
    tmp = dest.with_suffix(".partial")
    torch.save(value, tmp)
    os.replace(tmp, dest)


def policies(dev, pred, ranking=rank):
    candidates = list(calibration(dev, pred))
    eligible = [(rule, data) for limit, rule, data in candidates if limit == 6]
    best = max(eligible, key=lambda p: ranking(p[1]))
    rule, metrics = best
    strict = next(
        (r, m)
        for limit, r, m in candidates
        if limit == 1 and r.hits == rule.hits and r.late_discount == rule.late_discount
    )
    return best, strict, candidates


def onset_rank(metrics):
    return (metrics["by250"], metrics["by350"], metrics["by500"], -metrics["near_alarms"])


def prefix_rank(metrics):
    return (metrics["under100"], metrics["by250"], metrics["by350"], -metrics["near_alarms"])


def output_summary(dev, preds, settings, split):
    for model, rule in settings.items():
        by_clip = apply(dev, preds, rule)
        out = [dict(id=k, early=v) for k, v in by_clip.items()]
        write(ROOT / f"{model}-{split}.json", out)
        result = measure(dev.rows, by_clip)
        write(ROOT / f"score-{model}-{split}.json", result)
        display(result, split, model)
        allowance(dev.rows, by_clip, split, model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--name", default="early-head")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--drop", type=float, default=0.16)
    p.add_argument("--seed", type=int, default=9856)
    design = p.add_mutually_exclusive_group()
    design.add_argument("--branch", choices=("labels", "teacher"), help="Use layer 16 alone")
    design.add_argument(
        "--timing", choices=("onset", "prefix"), help="Train for 250 or under 100 ms"
    )
    args = p.parse_args()
    if args.branch and args.name == "early-head":
        args.name = "branch-" + args.branch
    if args.timing and args.name == "early-head":
        args.name = args.timing + "-head"
    if not args.name.replace("-", "").isalnum() or args.epochs < 1:
        p.error("Invalid run")
    dest = MODELS / (args.name + ".pt")
    out = ROOT / args.name
    if dest.exists() or (out / "selection.json").exists():
        p.error("Use a new name to retain previous runs")
    out.mkdir(parents=True, exist_ok=True)
    setup(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.monotonic()
    print("Verifying frozen features", flush=True)
    train = Features("train", mode=args.timing or "original")
    dev = Features("dev")
    teacher = None
    if args.branch == "teacher":
        from .branch_loss import Teaching

        teacher = Teaching(train)
    tag = args.timing or ("bteach" if teacher else "bplain" if args.branch else "head")
    ranking = {"prefix": prefix_rank, "onset": onset_rank}.get(args.timing, rank)
    goal = {"prefix": "under100", "onset": "by250"}.get(args.timing, "by500")
    duration = len(train.shards) * args.epochs
    print(
        "Train",
        len(train.rows),
        "clips",
        sum(train.frames),
        "frames",
        len(train.shards),
        "updates per epoch",
        flush=True,
    )

    def status(epoch, batch, done, time_left=0):
        report(
            phase=14 if args.timing else 12 if args.branch else 4,
            target_delay=100 if args.timing == "prefix" else 250 if args.timing else 500,
            branch_teacher=int(teacher is not None),
            chunk=80,
            epoch=epoch,
            epochs=args.epochs,
            batch=batch,
            batches=len(train.shards),
            done=done,
            total=duration,
            elapsed=time.monotonic() - start,
            eta=time_left,
        )

    status(1, 0, 0)
    inputs = 1024 if args.branch else 2048
    net = Head(args.width, args.drop, inputs)
    net.normalize(*(x[:inputs] for x in train.moments()))
    net.to(args.device)
    print("Trainable parameters", sum(t.numel() for t in net.parameters()), flush=True)
    opt = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015)
    schedule = optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        total_steps=duration,
        pct_start=0.085,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    w = torch.tensor([1.0, 4.0, 5.0, 10.0, 14.0, 9.0], device=args.device)
    horizons = torch.tensor([0.52, 0.29, 0.19], device=args.device)
    history = []
    best = None
    peak = 0.0
    setup_time = time.monotonic() - start
    begin = time.monotonic()
    done = 0
    for epoch in range(1, args.epochs + 1):
        t = time.monotonic()
        net.train()
        cumulative = 0.0
        for batch, (q, s, y, _, offset) in enumerate(train.batches(rng), 1):
            x = unpack(q, s, args.device, inputs)
            labels = torch.from_numpy(y).to(device=args.device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            pred_batch = net(x)
            loss = losses(pred_batch, labels, w, horizons)
            if teacher:
                loss = loss + 0.65 * teacher.kl(offset, pred_batch, labels, horizons)
            del pred_batch
            loss.backward()
            clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            schedule.step()
            cumulative += loss.detach()
            done += 1
            del x, labels, loss
            # A shard can expand to 75 MiB before dropout and gradients.
            # Bound how many command buffers may retain those tensors.
            if args.device == "mps" and batch % 2 == 0:
                torch.mps.synchronize()
                used = torch.mps.driver_allocated_memory() / 2**20
                peak = max(peak, used)
                if used > 1650:
                    torch.mps.empty_cache()
            if batch % 8 == 0 or batch == len(train.shards):
                if not np.isfinite(float(cumulative)):
                    raise ArithmeticError("Non-finite objective")
                if args.device == "mps":
                    peak = max(peak, torch.mps.driver_allocated_memory() / 2**20)
                eta = (time.monotonic() - begin) * (duration - done) / done
                status(epoch, batch, done, eta)
                if batch % 64 == 0:
                    print(
                        epoch,
                        batch,
                        "/",
                        len(train.shards),
                        "secs",
                        round(time.monotonic() - t, 2),
                        "peak MiB",
                        round(peak),
                        flush=True,
                    )
        train_secs = time.monotonic() - t
        pred = inference(dev, net, args.device)
        scoring = time.monotonic()
        (rule, metric), (strict, quiet), choices = policies(dev, pred, ranking)
        row = dict(
            epoch=epoch,
            train_sec=train_secs,
            val_sec=scoring - t - train_secs,
            policy_sec=time.monotonic() - scoring,
            loss=float(cumulative) / batch,
            rule=asdict(rule),
            preview=metric,
            strict=quiet,
            strict_rule=asdict(strict),
            peak_mib=peak,
        )
        history.append(row)
        print(
            "Epoch",
            epoch,
            "loss",
            round(row["loss"], 5),
            "sec",
            round(time.monotonic() - t, 1),
            "preview",
            rule,
            {
                k: metric[k]
                for k in ("hits", "under100", "by250", "by350", "by500", "clean_rate", "near_rate")
            },
            "strict",
            quiet[goal],
            flush=True,
        )
        write(
            out / f"grid-{epoch:02}.json",
            [dict(limit=limit, rule=asdict(r), metrics=m) for limit, r, m in choices],
        )
        write(out / "history.json", history)
        if best is None or ranking(metric) > ranking(best["preview"]):
            best = row
            safe_save(
                dest,
                {
                    "args": vars(args),
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "selection": best,
                },
            )
            if args.name == "early-head":
                output_summary(dev, pred, {"head": rule, "strict": strict}, "dev")
            np.save(out / "dev-margins.npy", pred)
        if args.name == "early-head" or args.branch or args.timing:
            values = dict(
                epoch=best["epoch"],
                latest_epoch=epoch,
                last=metric[goal],
                best=best["preview"][goal],
                timed=metric["timed_targets"],
                reserve=40,
            )
            values[f"epoch_{epoch}"] = metric[goal]
            if args.timing:
                values["current_under100"] = metric["under100"]
                values["current_250"] = metric["by250"]
                values["current_350"] = metric["by350"]
                values["current_rate"] = metric["clean_rate"]
            report(**{tag + "_" + k: v for k, v in values.items()})
    record = dict(
        model=dest.name,
        digest=digest(dest),
        training=vars(args),
        best=best,
        setup_seconds=setup_time,
        total_seconds=time.monotonic() - start,
        updates=done,
        parameters=sum(v.numel() for v in net.parameters()),
        inputs={s: digest(ROOT / (s + ".jsonl")) for s in ("dev", "train")},
    )
    if teacher:
        record["teacher"] = teacher.fingerprint
    write(out / "selection.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
