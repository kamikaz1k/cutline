"""Single GPU worker. Changes all 24 pretrained blocks, with a paired frozen control."""

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .encoder import DEPTH, load_encoder, reference, to_mlx
from .task import CLASSES, FEATURES, TASK, Head, labels, objective, schedule

SEED = 12406
WARM, EPOCHS = 5, 12
SNAPSHOTS = (8, 12)


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


class Data:
    """All tensors stay on one GPU. Each clip gets independent causal state."""

    def __init__(self, folder, info, device):
        n = info["ticks"]
        self.x = torch.empty((n, 1024), dtype=torch.float16, device=device)
        self.y = torch.empty((n, len(TASK)), dtype=torch.int8, device=device)
        lengths, kinds = [], []
        offset = count = 0
        for i, rec in enumerate(info["parts"][1:]):
            assert rec["file"] == f"prefix-{i:03d}.npz"
            p = folder / rec["file"]
            assert sha(p) == rec["sha256"]
            with np.load(p, allow_pickle=False) as f:
                x, l, k, ev = f["x"], f["lengths"], f["kind"], f["events"]
            assert len(l) == len(k) and x.shape == (int(l.sum()), 1024)
            assert x.dtype == np.float16 and np.isin(k, [0, 1, 2]).all()
            assert all(k[j] == 2 for j in ev[:, 0])
            sl = slice(offset, offset + len(x))
            self.x[sl].copy_(torch.from_numpy(x))
            self.y[sl].copy_(torch.from_numpy(labels(l, ev)))
            lengths.extend(map(int, l))
            kinds.extend(map(int, k))
            offset += len(x)
            count += len(ev)
        assert n == offset == 1890124 and count == 8268 and len(lengths) == 30768
        self.plan = []
        lens = np.array(lengths)
        off = lens.cumsum() - lens
        for a, b, width in schedule(lengths):
            ticks = np.arange(width)[None, :]
            valid = ticks < lens[a:b, None]
            ptr = off[a:b, None] + ticks
            # Invalid tail positions can only repeat the same clip's first frame.
            ptr = np.where(valid, ptr, off[a:b, None])
            sl = slice(int(off[a]), int(off[b - 1] + lens[b - 1]))
            self.plan.append(
                (
                    sl,
                    torch.tensor(ptr, device=device),
                    torch.tensor(valid, device=device),
                    torch.tensor(kinds[a:b], device=device),
                )
            )
        self.classes = torch.tensor(CLASSES, device=device)
        self.weights = torch.tensor(TASK, device=device)
        self.weights /= self.weights.sum()

    @torch.no_grad()
    def cache(self, encoder):
        device = self.x.device
        self.cache_x = torch.empty((len(self.x), FEATURES), device=device, dtype=torch.float16)
        encoder.eval()
        for i, (sl, ptr, valid, _) in enumerate(self.plan, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = encoder(self.x[ptr].float())
            self.cache_x[sl] = x[valid]
            if i % 40 == 0 or i == len(self.plan):
                yield {"cache": i, "cache_total": len(self.plan)}


def checkpoint(dest, name, head, net, base):
    """Export plain arrays in native inference layout, including every changed speech block."""
    files = {}

    def emit(suffix, arrays):
        p = dest / f"{name}-{suffix}.npz"
        assert not p.exists()
        for v in arrays.values():
            if not np.isfinite(v).all():
                raise FloatingPointError("Non-finite export")
        np.savez(p, **arrays)
        files[p.name] = sha(p)

    emit("head", {k: v.detach().float().cpu().numpy() for k, v in head.state_dict().items()})
    changes = []
    if net is not None:
        for i, layer in enumerate(net.layers):
            values = {}
            for k, t in layer.state_dict().items():
                key = f"layers.{i}." + k
                values[key] = to_mlx(key, t).half().cpu().numpy()
            # Compare the exported query matrices against the original, including the storage cast.
            key = f"layers.{i}.self_attn.linear_q.weight"
            g = values[key].astype(np.float32) - base[i].astype(np.float32)
            changes.append(float(np.abs(g).mean()))
            emit(f"layer{i + 1:02d}", values)
        assert len(changes) == DEPTH and min(changes) > 0
    return files, changes


def step(data, idx, head, net):
    _, ptr, valid, kind = data.plan[idx]
    y = data.y[ptr].long().masked_fill(~valid.unsqueeze(-1), -100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = net(data.x[ptr].float()) if net is not None else data.cache_x[ptr].float()
        logits = head(features)
    return objective(logits, y, kind, data.classes, data.weights)


def run(root, spec, commit):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_float32_matmul_precision("highest")
    device = "cuda"
    root = Path(root)
    dest = root / spec["folder"]
    folder = root / "train"
    dest.mkdir(exist_ok=False)
    path = folder / "index.json"
    assert sha(path) == spec["index"]
    info = json.loads(path.read_bytes())
    assert (
        info["split"] == "train"
        and info["model"] == spec["base"]
        and info["manifest"] == spec["manifest"]
    )
    gpu = torch.cuda.get_device_name(0)
    assert torch.cuda.get_device_properties(0).total_memory > 70e9
    yield {"gpu": gpu, "online": 1}
    assert sha(root / "base.safetensors") == spec["base"]
    net = load_encoder(root / "base.safetensors", device)
    ref = folder / "reference.npz"
    assert sha(ref) == info["parts"][0]["sha256"]
    with np.load(ref, allow_pickle=False) as f:
        fp = reference(net, f)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf = reference(net, f)
    assert min(q["mean"] for q in fp.values()) > 0.992
    assert min(q["mean"] for q in bf.values()) > 0.975
    total = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert total == 604545024
    yield {"verified": 1, "parameters": total, "fp32": fp, "bf16": bf}
    data = Data(folder, info, device)
    batches = len(data.plan)
    yield {"loaded": 1, "load_seconds": time.monotonic() - start, "cache_total": batches}
    yield from data.cache(net)
    head = Head().to(device)
    head.normalize(data.cache_x[::23])
    base = [layer.self_attn.linear_q.weight.detach().half().cpu().numpy() for layer in net.layers]
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.015, fused=True)
    decay = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0014,
        total_steps=EPOCHS * batches,
        pct_start=0.09,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    log = []
    hashes = {}
    changed = {}
    record = {
        "spec": spec,
        "gpu": gpu,
        "fp32": fp,
        "bf16": bf,
        "encoder": total,
        "head": sum(p.numel() for p in head.parameters()),
        "seed": SEED,
        "epochs": log,
        "weights": hashes,
        "changes": changed,
        "batches": batches,
    }
    branch = None
    for phase in (1, 2):
        updating = phase == 2
        first = WARM + 1 if updating else 1
        last = EPOCHS
        if updating:
            assert branch is not None
            del data.cache_x
            torch.cuda.empty_cache()
            head.load_state_dict(branch["head"])
            opt.load_state_dict(branch["opt"])
            decay.load_state_dict(branch["scheduler"])
            groups = [
                {"params": list(net.layers[i : i + 8].parameters()), "lr": lr}
                for i, lr in zip((0, 8, 16), (5e-6, 1.2e-5, 1.8e-5), strict=True)
            ]
            encopt = torch.optim.AdamW(groups, weight_decay=0.01, eps=1e-8, fused=True)
            encdecay = torch.optim.lr_scheduler.OneCycleLR(
                encopt,
                max_lr=[g["lr"] for g in groups],
                total_steps=(last - WARM) * batches,
                pct_start=0.12,
                div_factor=16.0,
                final_div_factor=6.0,
                cycle_momentum=False,
            )
            net.train()
        head.train()
        steps = (last - first + 1) * batches
        elapsed = 0.0
        yield {
            "phase": phase,
            "epoch": 1,
            "epochs": last - first + 1,
            "batch": 0,
            "batches": batches,
            "done": 0,
            "total": steps,
            "loss": 0.0,
            "rate": 0.0,
            "estimate": 0.0,
        }
        for epoch in range(first, last + 1):
            torch.manual_seed(SEED + epoch)
            order = np.random.default_rng(SEED + epoch).permutation(batches)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            acc = torch.zeros((), device=device)
            gsum = torch.zeros((), device=device)
            for j, i in enumerate(order, 1):
                opt.zero_grad(set_to_none=True)
                if updating:
                    encopt.zero_grad(set_to_none=True)
                loss = step(data, int(i), head, net if updating else None)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
                if updating:
                    if j == 1 and epoch == first:
                        assert all(p.grad is not None for p in net.parameters())
                    grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    gsum += grad.detach()
                    encopt.step()
                    encdecay.step()
                opt.step()
                decay.step()
                acc += loss.detach()
                if j == 1 or j % 20 == 0 or j == batches:
                    value = float(acc) / j
                    g = float(gsum) / j
                    if not math.isfinite(g + value):
                        raise FloatingPointError("Gradient or loss is not finite")
                    dt = time.monotonic() - t0
                    done = (epoch - first) * batches + j
                    rate = done / (elapsed + dt)
                    yield {
                        "phase": phase,
                        "epoch": epoch - first + 1,
                        "epochs": last - first + 1,
                        "batch": j,
                        "batches": batches,
                        "done": done,
                        "total": steps,
                        "loss": value,
                        "grad": g,
                        "rate": rate,
                        "estimate": (steps - done) / rate,
                        "peak": torch.cuda.max_memory_allocated() / 1e9,
                    }
            elapsed += dt
            log.append({"phase": phase, "epoch": epoch, "loss": value, "grad": g, "seconds": dt})
            if not updating and epoch == WARM:
                branch = copy.deepcopy(
                    {
                        "head": head.state_dict(),
                        "opt": opt.state_dict(),
                        "scheduler": decay.state_dict(),
                    }
                )
            if epoch in SNAPSHOTS:
                name = ("tuned" if updating else "frozen") + str(epoch)
                files, delta = checkpoint(dest, name, head, net if updating else None, base)
                hashes.update(files)
                changed[name] = delta
                save(dest / "worker.json", record)
                commit()
                yield {"checkpoint": name, "minutes": (time.monotonic() - start) / 60}
    record["seconds"] = time.monotonic() - start
    record["peak"] = torch.cuda.max_memory_allocated() / 1e9
    save(dest / "worker.json", record)
    commit()
    yield {"finished": record, "trained": 1, "phase": 3}
