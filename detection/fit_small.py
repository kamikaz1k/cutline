"""Matched acoustic students with and without supervision from the frozen detector."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import time
import numpy as np
import torch
from torch import nn, optim

from .corpus import ROOT, write, digest
from .distill import open_archive, fingerprint
from .evaluate import export
from .fit import MODELS, safe_save, setup, policies, output_summary
from .gate import rank
from .progress import report
from .small_data import Acoustic
from .tiny_student import Small, augment, objective, predict, EMBED, STAGES


def one_epoch(
    net,
    ema,
    device,
    batches,
    opt,
    schedule,
    weights,
    horizons,
    aux,
    epoch,
    epochs,
    rng,
    progress,
    params,
):
    net.train()
    total = 0.0
    peak = 0.0
    start = time.monotonic()
    for j, (x, y, _, _, extra) in enumerate(batches, 1):
        perturb = augment(x.shape, rng, device)
        labels = torch.from_numpy(y).to(device=device, dtype=torch.long)
        inputs = torch.from_numpy(x).to(device)
        targets = None if extra is None else tuple(torch.from_numpy(t).to(device) for t in extra)
        opt.zero_grad(set_to_none=True)
        logits, h = net(inputs, perturb)
        strength = 1.0 - 0.55 * ((epoch - 1) / max(1, epochs - 1)) ** 2
        loss = objective(logits, h, labels, weights, horizons, aux, targets, strength)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        schedule.step()
        total += loss.detach()
        del perturb, inputs, labels, targets, logits, h, loss
        if j % 8 == 0:
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters(), strict=True):
                    a.lerp_(b, 0.1)
        if device == "mps":
            # Finish queued kernels before the next set of activations is allocated.
            torch.mps.synchronize()
            mb = torch.mps.driver_allocated_memory() / 2**20
            peak = max(peak, mb)
            if mb > 1650:
                torch.mps.empty_cache()
        if j % 8 == 0:
            if not np.isfinite(float(total)):
                raise FloatingPointError("Non-finite training objective")
            progress(j)
            if j % 128 == 0:
                print(
                    epoch,
                    j,
                    "sec",
                    round(time.monotonic() - start, 1),
                    "loss",
                    round(float(total) / j, 5),
                    "peak MiB",
                    round(peak),
                    flush=True,
                )
    progress(j)
    return float(total) / j, peak, j


def run(args):
    setup(args.device)
    mode = "student" if args.teacher else "labels"
    name = args.name or ("small-distilled" if args.teacher else "small-labels")
    if not name.replace("-", "").isalnum() or args.epochs < 2:
        raise ValueError("Invalid options")
    dest = MODELS / (name + ".pt")
    out = ROOT / name
    if dest.exists() or (out / "selection.json").exists():
        raise FileExistsError("Use a different name to preserve that comparison")
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    train = Acoustic("train")
    dev = Acoustic("dev")
    teach = open_archive(train) if args.teacher else None
    net = Small(args.dropout)
    net.set_normalization(train.info)
    net.to(args.device)
    ema = deepcopy(net).eval().requires_grad_(False)
    aux = nn.Linear(STAGES[-1][0], EMBED).to(args.device)
    params = list(net.parameters()) + (list(aux.parameters()) if args.teacher else [])
    nparams = sum(t.numel() for t in net.parameters())
    size = train.sizes(args.frames)
    updates = args.epochs * size
    print(name, "epochs", args.epochs, "updates/epoch", size, "parameters", nparams, flush=True)
    opt = optim.AdamW(params, lr=0.001, weight_decay=0.025)
    schedule = optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=updates,
        pct_start=0.115,
        div_factor=10.0,
        final_div_factor=25.0,
    )
    weights = torch.tensor([1.0, 4.0, 5.0, 10.0, 14.0, 9.0], device=args.device)
    horizons = torch.tensor([0.52, 0.29, 0.19], device=args.device)
    history = []
    best = None
    peak = 0
    begin = time.monotonic()
    inputs = {k: digest(ROOT / (k + ".jsonl")) for k in ("train", "dev")}
    for epoch in range(1, args.epochs + 1):

        def status(batch, epoch=epoch):
            done = (epoch - 1) * size + batch
            now = time.monotonic()
            eta = (now - begin) * (updates - done) / max(done, 1) if done else 0
            report(
                phase=7,
                distill=int(args.teacher),
                epoch=epoch,
                epochs=args.epochs,
                done=done,
                total=updates,
                batch=batch,
                batches=size,
                chunk=80,
                elapsed=now - start,
                eta=eta,
            )

        status(0)
        t = time.monotonic()
        batches = train.groups(rng, teach, args.frames)
        loss, high, n = one_epoch(
            net,
            ema,
            args.device,
            batches,
            opt,
            schedule,
            weights,
            horizons,
            aux,
            epoch,
            args.epochs,
            rng,
            status,
            params,
        )
        if n != size:
            raise RuntimeError("Unexpected update count")
        peak = max(peak, high)
        train_sec = time.monotonic() - t
        if args.device == "mps":
            torch.mps.empty_cache()
        pred = predict(dev, ema, args.device, frame_cap=args.frames)
        scored = time.monotonic()
        (rule, metric), (strict, quiet), grid = policies(dev, pred)
        rec = dict(
            epoch=epoch,
            loss=loss,
            peak_mib=peak,
            train_sec=train_sec,
            val_sec=scored - t - train_sec,
            policy_sec=time.monotonic() - scored,
            rule=asdict(rule),
            strict_rule=asdict(strict),
            preview=metric,
            strict=quiet,
        )
        history.append(rec)
        write(out / "history.json", history)
        write(
            out / f"grid-{epoch:02}.json",
            [dict(limit=b, rule=asdict(r), metrics=m) for b, r, m in grid],
        )
        print(
            "Epoch",
            epoch,
            "loss",
            round(loss, 5),
            "sec",
            round(time.monotonic() - t, 1),
            "hits",
            metric["hits"],
            "timely",
            metric["by500"],
            "strict",
            quiet["by500"],
            "false",
            metric["clean_rate"],
            "near",
            metric["near_rate"],
            flush=True,
        )
        if best is None or rank(metric) > rank(best["preview"]):
            best = rec
            safe_save(
                dest,
                dict(
                    args=vars(args),
                    selection=best,
                    state={k: v.detach().cpu() for k, v in ema.state_dict().items()},
                ),
            )
            if not args.name:
                output_summary(dev, pred, {mode: rule, mode + "strict": strict}, "dev")
            np.save(out / "dev-margins.npy", pred)
        head = {
            "epoch": best["epoch"],
            "latest_epoch": epoch,
            "last": metric["by500"],
            "best": best["preview"]["by500"],
            "timed": metric["timed_targets"],
            "reserve": 40,
            "epoch_" + str(epoch): metric["by500"],
        }
        if not args.name:
            report(**{mode + "_" + k: v for k, v in head.items()})
    saved = torch.load(dest, map_location="cpu", weights_only=True)
    ema.load_state_dict(saved["state"])
    weights_path = dest.with_suffix(".npz")
    export(weights_path, ema)
    frozen = dict(
        mode=mode,
        numpy=digest(weights_path),
        source=digest(dest),
        rule=best["rule"],
        strict=best["strict_rule"],
    )
    write(dest.with_suffix(".json"), frozen)
    write(out / "locked.json", frozen)
    record = dict(
        model=dest.name,
        digest=frozen["source"],
        training=vars(args),
        best=best,
        setup_seconds=begin - start,
        total_seconds=time.monotonic() - start,
        updates=updates,
        parameters=nparams,
        inputs=inputs,
        teacher=fingerprint() if args.teacher else None,
    )
    write(out / "selection.json", record)
    print("Locked", name, "epoch", best["epoch"], "after", record["total_seconds"], "s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--name")
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--frames", type=int, default=3200)
    p.add_argument("--seed", type=int, default=12294)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--lr", type=float, default=0.0016)
    run(p.parse_args())


if __name__ == "__main__":
    main()
