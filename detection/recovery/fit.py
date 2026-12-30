"""Single-worker cross-fitting and verifier training. No labels outside the training split."""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import optim

from ..bird_head import TASKS, Detector, objective
from .dataset import Dataset, digest
from .model import TASK, VARIANTS, Verifier, verifier_loss

PLAN = (("fold0", 9), ("fold1", 9), ("fold2", 9), *((k, 12) for k in VARIANTS))
SEED = 24611
# The comparison pass is a disposable copy of the original head trained on all
# training clips. No output or parameter from it is used to train a verifier.
TIMING_EPOCHS = 2


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def store(path, net):
    params = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    assert all(np.isfinite(a).all() for a in params.values())
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **params)
    path.with_suffix(".tmp").replace(path)
    return digest(path)


def restore(path, net, sha):
    if digest(path) != sha:
        raise ValueError("Unexpected weights")
    with np.load(path, allow_pickle=False) as params:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})


def configure(device):
    torch.set_num_threads(2 if device == "cuda" else 6)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("highest")


def create(data, name, holdout):
    primary = name.startswith("fold") or name == "timing"
    seed = SEED if name == "timing" else (SEED + 101 + holdout if primary else SEED + 333)
    torch.manual_seed(seed)
    if primary:
        net = Detector()
        net.normalize(*data.normalize("x", holdout))
    else:
        net = Verifier(name)
        net.normalize({k: data.normalize(k) for k in ["x", "sound"]})
    return net.to(data.device), seed


def train(data, net, plan, epochs, seed, name):
    """The original 12-epoch schedule, stopping the cross-fit replicas at epoch nine."""
    primary = isinstance(net, Detector)
    device = data.device
    batches = len(plan)
    weights = torch.tensor([1.0, 4.0, 5.0, 10.0, 14.0, 9.0], device=device)
    heads = torch.tensor(TASKS["joint"] if primary else TASK, device=device)
    optimizer = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.002 if primary else 0.0016,
        total_steps=batches * 12,
        pct_start=0.085,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    net.train()
    for epoch in range(1, epochs + 1):
        sync(device)
        start = time.monotonic()
        rng = np.random.default_rng(seed + epoch)
        shifts = np.random.default_rng(seed + 90_000 + epoch)
        torch.manual_seed(seed + epoch)
        loss_sum = 0.0
        for j, i in enumerate(rng.permutation(batches), 1):
            view = int(shifts.random() < 0.5)
            values, y, kind = data.batch(plan[i], view, primary)
            optimizer.zero_grad(set_to_none=True)
            pred = net(*values)
            loss = (
                objective(pred, y, weights, heads)
                if primary
                else verifier_loss(pred, y, weights, heads, kind)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach()
            if j % 50 == 0 or j == batches:
                avg = float(loss_sum) / j
                if not math.isfinite(avg):
                    raise FloatingPointError(f"Failed {name} epoch {epoch} batch {j}")
                yield {
                    "epoch": epoch,
                    "epochs": epochs,
                    "batches": batches,
                    "batch": j,
                    "seconds": time.monotonic() - start,
                    "loss": avg,
                }


@torch.no_grad()
def held_out(data, net, fold):
    """Store both clocks only on clips completely excluded from the fit."""
    net.eval()
    forecast = data.plan(fold, True)
    expected = int(data.counts[fold, 1])
    assert sum(int(b.valid.sum().item()) for b in forecast) == expected
    # The fixed summary tests the held-out rows without selecting any rule.
    record = []
    for view in (0, 1):
        counts = torch.zeros(4, device=data.device, dtype=torch.long)
        for b in forecast:
            (x,), y, kind = data.batch(b, view, True)
            out = net(x)
            m = out[..., 1:] - out[..., :1]
            data.scores[view, b.idx[b.valid]] = m[b.valid].half()
            values, labels = m[:, :, 2].max(dim=-1)
            positive = (y[:, :, 2] > 0) & b.valid
            alert = (values >= 2) & b.valid
            counts += torch.stack(
                [
                    positive.sum(),
                    (positive & alert & (labels + 1 == y[:, :, 2])).sum(),
                    (alert & (kind == 0)).sum(),
                    (alert & (kind == 1)).sum(),
                ]
            )
        record.append(counts.cpu().tolist())
    return {
        "fold": fold,
        "clips": int(data.counts[fold, 0]),
        "ticks": expected,
        "timed": int(data.counts[fold, 2]),
        "confusable": int(data.counts[fold, 3]),
        "midWindowFrameCounts": record,
    }


def export_scores(data, folder, signature):
    f = folder / "out-of-fold.npy"
    tmp = f.with_suffix(".tmp")
    for chunk in data.scores.split(60000, dim=1):
        if not torch.isfinite(chunk).all().item():
            raise ValueError("Missing held-out predictions")
    with tmp.open("wb") as stream:
        np.save(stream, data.scores.cpu().numpy(), allow_pickle=False)
    tmp.replace(f)
    summary = {"recipe": signature, "sha256": digest(f), "file": f.name, "bytes": f.stat().st_size}
    save(folder / "out-of-fold.json", summary)
    return summary


def run(root, device, index, signature, commit):
    if not os.environ.get("MODAL_TASK_ID"):
        raise RuntimeError("Launch through scripts/recovery_modal.py")
    configure(device)
    root = Path(root)
    folder = root / ("work-" + signature[:12])
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    data = Dataset(1890124, device)
    yield from data.load(root / "train", index)
    full = data.plan()
    assert len(full) == 500
    plans = [data.plan(f) for f in range(3)]
    total = sum(len(plans[i] if i < 3 else full) * epochs for i, (_, epochs) in enumerate(PLAN))
    meta = {
        "recipe": signature,
        "index": index,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": str(torch.__version__),
        "counts": data.counts.tolist(),
        "secondsLoading": time.monotonic() - started,
        "total": total,
        "jobs": len(PLAN),
    }
    yield {"worker": meta}
    timing = folder / "timing.json"
    if not timing.exists():
        net, seed = create(data, "timing", None)
        timed = []
        for step in train(data, net, full, TIMING_EPOCHS, seed, "timing"):
            yield {"timing": 1, **step}
            if step["batch"] == step["batches"]:
                timed.append(step)
        del net
        save(timing, {**meta, "timing": timed, "discarded": True})
        commit()
    measured = json.loads(timing.read_text())
    assert measured["recipe"] == signature
    yield {"measured": measured}
    done = 0
    start = time.monotonic()
    n_trained = 0
    for index_job, (name, epochs) in enumerate(PLAN):
        if index_job == 3:
            info = export_scores(data, folder, signature)
            commit()
            yield {"crossfit": info}
        fold = index_job if index_job < 3 else None
        plan = plans[fold] if fold is not None else full
        count = len(plan) * epochs
        net, seed = create(data, name, fold)
        filename = folder / (name + ".json")
        weights = {}
        record = {
            "name": name,
            "recipe": signature,
            "seed": seed,
            "epochs": [],
            "weights": weights,
            "clips": int(
                data.counts[:, 0].sum() - (data.counts[fold, 0] if fold is not None else 0)
            ),
            "parameters": parameters(net),
            "fold": fold,
            "batches": len(plan),
        }
        if filename.exists():
            record = json.loads(filename.read_text())
            assert record["recipe"] == signature and len(record["epochs"]) == epochs
            for local, sha in record["weights"].items():
                assert digest(folder / local) == sha
            if fold is not None:
                key = f"{name}-09.npz"
                restore(folder / key, net, record["weights"][key])
        else:
            for step in train(data, net, plan, epochs, seed, name):
                j = (step["epoch"] - 1) * len(plan) + step["batch"]
                eta = (time.monotonic() - start) / (n_trained + j) * (total - done - j)
                yield {
                    "job": index_job + 1,
                    "jobs": len(PLAN),
                    "total": total,
                    "done": done + j,
                    "eta": eta,
                    "complete": index_job,
                    **step,
                }
                if step["batch"] == len(plan):
                    record["epochs"].append(step)
                    if step["epoch"] == epochs or (fold is None and step["epoch"] in (6, 9)):
                        key = f"{name}-{step['epoch']:02d}.npz"
                        weights[key] = store(folder / key, net)
            n_trained += count
        if fold is not None:
            record["excluded"] = held_out(data, net, fold)
        del net
        save(filename, record)
        commit()
        done += count
        yield {"completed": record, "done": done, "complete": index_job + 1}
    assert done == total
    meta.update(
        seconds=time.monotonic() - started,
        peakMiB=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    )
    save(folder / "worker.json", meta)
    commit()
    yield {"finished": meta}
