"""Single-worker depth distillation. The teacher clock never gets ahead of the student."""

import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..cadence.fit import Data as Prefixes
from ..cadence.task import DetectorHead
from ..nemotune.encoder import load_encoder, positions, reference, to_mlx
from ..nemotune.fit import save, sha
from ..nemotune.task import objective
from ..student.model import teach
from . import DEPTHS, LAYOUT, SEED, SNAPS

WARM, JOINT = 5, 7
EPOCHS = WARM + JOINT


def encode(layers, x):
    depth = len(layers)
    split, taps = LAYOUT[depth]
    b, n, d = x.shape
    assert n % 4 == 0 and d == 1024
    t = n // 4
    y = x.reshape(b, t, 4, d).transpose(1, 2).reshape(b * 4, t, d)
    pos, mask = positions(t, x.device)
    for i in range(split):
        y = layers[i](y, pos, mask)
    phases = y.reshape(b, 4, t, d)
    fast = phases.transpose(1, 2).reshape(b, n, d)
    slow = phases[:, 0].contiguous()
    accum = []
    for i in range(split, depth):
        slow = layers[i](slow, pos, mask)
        if i + 1 in taps:
            accum.append(slow)
    assert len(accum) == 4
    return fast, torch.cat(accum, -1)


class Data(Prefixes):
    def teachers(self, folder, info, targets):
        device = self.x.device
        self.old = torch.empty(
            (len(self.x) // 4, 3, 5), device=device, dtype=torch.float16
        )
        self.rapid = torch.empty(
            (len(self.x), 15, 5), device=device, dtype=torch.float16
        )
        pos = 0
        for i, (src, part) in enumerate(
            zip(info["parts"], targets["parts"], strict=True)
        ):
            assert part["file"] == f"scores-{i:03d}.npz"
            p = folder / part["file"]
            assert sha(p) == part["sha256"]
            with np.load(folder / src["file"], allow_pickle=False) as f:
                lens = f["lengths"] * 4
            with np.load(p, allow_pickle=False) as f:
                assert np.array_equal(lens, f["lengths"])
                orig, rapid = f["original"], f["rapid"]
            n = int(lens.sum())
            assert orig.shape == (n // 4, 3, 5) and rapid.shape == (n, 15, 5)
            self.old[pos // 4 : (pos + n) // 4].copy_(torch.from_numpy(orig))
            self.rapid[pos : pos + n].copy_(torch.from_numpy(rapid))
            pos += n
        assert pos == len(self.x)
        assert all(v.isfinite().all() for v in self.rapid.split(65536))
        assert self.old.isfinite().all()

    def precompute(self, layers):
        n = len(self.x)
        self.f = torch.empty_like(self.x)
        self.s = torch.empty((n // 4, 4096), device=self.x.device, dtype=torch.float16)
        layers.eval()
        for i, (sl, p, m, _) in enumerate(self.plan, 1):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fast, slow = encode(layers, self.x[self.expand(p)].float())
                self.f[sl.start * 4 : sl.stop * 4] = fast.reshape(*m.shape, 4, 1024)[
                    m
                ].flatten(0, 1)
                self.s[sl] = slow[m]
            if i % 25 == 0 or i == len(self.plan):
                yield {"cache": i, "cache_total": len(self.plan)}

    def loss(self, idx, head, layers):
        _, ptr, valid, kind = self.plan[idx]
        quad = self.expand(ptr)
        truth = (
            self.y[quad]
            .long()
            .masked_fill(~valid.repeat_interleave(4, 1)[..., None], -100)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = (
                encode(layers, self.x[quad].float())
                if layers is not None
                else (self.f[quad], self.s[ptr])
            )
            pred = head(*features)
        hard = objective(pred, truth, kind, self.weights, self.tasks)
        kd = teach(
            "both",
            pred,
            truth,
            kind,
            self.weights,
            self.tasks,
            self.old[ptr],
            self.rapid[quad],
        )
        return hard + 0.5 * kd, hard.detach(), kd.detach()


def export(folder, tag, head, layers, base):
    weights = {}

    def emit(suffix, values):
        path = folder / f"{tag}-{suffix}.npz"
        assert not path.exists() and all(np.isfinite(v).all() for v in values.values())
        np.savez(path, **values)
        weights[path.name] = sha(path)

    emit(
        "head",
        {k: t.detach().float().cpu().numpy() for k, t in head.state_dict().items()},
    )
    changes = []
    for i, layer in enumerate(layers):
        state = {
            f"layers.{i}." + k: to_mlx(k, t).half().cpu().numpy()
            for k, t in layer.state_dict().items()
        }
        assert len(state) == 26
        delta = state[f"layers.{i}.self_attn.linear_q.weight"].astype("f") - base[
            i
        ].astype("f")
        changes.append(float(np.abs(delta).mean()))
        emit(f"layer{i + 1:02d}", state)
    assert len(changes) == len(layers) and min(changes) > 0
    return weights, changes


@torch.no_grad()
def causal(layers, head, data):
    head.eval()
    x = data.x[:128].unsqueeze(0).float()
    other = x.clone()
    other[:, 73:] = 0.0
    z = head(*encode(layers, torch.cat((x, other))))
    torch.testing.assert_close(z[0, :73], z[1, :73], atol=1e-4, rtol=1e-5)
    assert (z[0, 73:] - z[1, 73:]).abs().max() > 0.001
    head.train()


def one_run(k, base_net, data, dest, record, commit, start):
    depth = DEPTHS[k]
    batches = len(data.plan)
    yield {
        "depth": depth,
        "epoch": 0,
        "batch": 0,
        "cache": 0,
        "cache_total": batches,
        "batches": batches,
        "phase": 0,
        "completed": k,
        "done": 0,
        "total": batches * EPOCHS,
    }
    torch.manual_seed(SEED)
    layers = copy.deepcopy(base_net.layers[:depth])
    count = sum(p.numel() for p in layers.parameters() if p.requires_grad)
    assert count == 25189376 * depth
    head = DetectorHead().cuda()
    record["parameters"][str(depth)] = {
        "encoder": count,
        "head": sum(p.numel() for p in head.parameters()),
    }
    base = [
        layer.self_attn.linear_q.weight.detach().half().cpu().numpy()
        for layer in layers
    ]
    yield from data.precompute(layers)
    head.normalize(data.f[::97], data.s[::23])
    causal(layers, head, data)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.015, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00125,
        total_steps=EPOCHS * batches,
        pct_start=0.09,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    for epoch in range(1, EPOCHS + 1):
        joint = epoch > WARM
        if epoch == WARM + 1:
            del data.f, data.s
            torch.cuda.empty_cache()
            layers.train()
            edges = [0, depth // 3, depth * 2 // 3, depth]
            groups = [
                {"params": list(layers[a:b].parameters()), "lr": rate}
                for a, b, rate in zip(
                    edges[:-1], edges[1:], (7e-6, 1.2e-5, 1.8e-5), strict=True
                )
            ]
            encopt = torch.optim.AdamW(groups, weight_decay=0.01, eps=1e-8, fused=True)
            schedule_net = torch.optim.lr_scheduler.OneCycleLR(
                encopt,
                max_lr=[g["lr"] for g in groups],
                total_steps=JOINT * batches,
                pct_start=0.12,
                div_factor=16.0,
                final_div_factor=6.0,
                cycle_momentum=False,
            )
        torch.manual_seed(SEED + epoch)
        order = np.random.default_rng(SEED + epoch).permutation(batches)
        acc = torch.zeros(4, device="cuda")
        torch.cuda.synchronize()
        begin = time.monotonic()
        for j, idx in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            if joint:
                encopt.zero_grad(set_to_none=True)
            loss, hard, kd = data.loss(int(idx), head, layers if joint else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
            if joint:
                if j == 1 and epoch == WARM + 1:
                    assert all(p.grad is not None for p in layers.parameters())
                    assert all(
                        layer.self_attn.linear_q.weight.grad.norm() > 0
                        for layer in layers
                    )
                grad = torch.nn.utils.clip_grad_norm_(layers.parameters(), 1.0)
                acc[3] += grad.detach()
                encopt.step()
                schedule_net.step()
            opt.step()
            scheduler.step()
            acc[:3] += torch.stack((loss.detach(), hard, kd))
            if j == 1 or j % 20 == 0 or j == batches:
                values = (acc / j).tolist()
                assert np.isfinite(values).all()
                elapsed = time.monotonic() - begin
                stats = {
                    "depth": depth,
                    "epoch": epoch,
                    "phase": 2 if joint else 1,
                    "loss": values[0],
                    "hard": values[1],
                    "kd": values[2],
                    "grad": values[3],
                    "seconds": elapsed,
                }
                yield dict(
                    **stats,
                    batch=j,
                    batches=batches,
                    rate=j / elapsed,
                    done=(epoch - 1) * batches + j,
                    total=batches * EPOCHS,
                    peak=torch.cuda.max_memory_allocated() / 1e9,
                )
        record["epochs"].append(stats)
        if epoch in SNAPS:
            causal(layers, head, data)
            tag = f"d{depth:02d}-e{epoch:02d}"
            files, changes = export(dest, tag, head, layers, base)
            record["weights"].update(files)
            record["changes"][tag] = changes
            record["elapsed"] = time.monotonic() - start
            save(dest / "checkpoints.json", record)
            commit()
            yield {
                "checkpoint": tag,
                "completed": k + int(epoch == EPOCHS),
                "minutes": record["elapsed"] / 60,
                "snapshots": len(record["changes"]),
            }


def run(root, spec, commit):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_properties(0).total_memory > 70e9
    torch.set_float32_matmul_precision("highest")
    root = Path(root)
    dest = root / spec["folder"]
    dest.mkdir(exist_ok=False)
    gpu = torch.cuda.get_device_name(0)
    yield {"gpu": gpu, "online": 1}
    folder = root / "train"
    index = folder / "index.json"
    scores = folder / "teachers.json"
    assert sha(index) == spec["index"] and sha(scores) == spec["targets"]
    assert (
        sha(root / "base.safetensors") == spec["base"]
        and sha(folder / "reference.npz") == spec["ref"]
    )
    info = json.loads(index.read_bytes())
    targets = json.loads(scores.read_bytes())
    assert info["input"]["split"] == targets["split"] == "train"
    assert info["manifest"] == spec["manifest"] and info["model"] == spec["base"]
    assert targets["source"] == spec["index"]
    base = load_encoder(root / "base.safetensors", "cuda")
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        fp = reference(base, f)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf = reference(base, f)
    assert (
        min(v["mean"] for v in fp.values()) > 0.992
        and min(v["mean"] for v in bf.values()) > 0.975
    )
    yield {"verified": 1, "fp32": fp, "bf16": bf}
    data = Data(folder, info, "cuda")
    data.teachers(folder, info, targets)
    yield {"loaded": 1, "load_seconds": time.monotonic() - start}
    record = {
        "spec": spec,
        "gpu": gpu,
        "seed": SEED,
        "fp32": fp,
        "bf16": bf,
        "parameters": {},
        "epochs": [],
        "changes": {},
        "weights": {},
        "batches": len(data.plan),
        "load_seconds": time.monotonic() - start,
    }
    for k in range(len(DEPTHS)):
        yield from one_run(k, base, data, dest, record, commit, start)
        gc.collect()
        torch.cuda.empty_cache()
    record["seconds"] = time.monotonic() - start
    record["peak"] = torch.cuda.max_memory_allocated() / 1e9
    save(dest / "worker.json", record)
    commit()
    yield {
        "finished": record,
        "trained": 1,
        "completed": 4,
        "minutes": record["seconds"] / 60,
    }
