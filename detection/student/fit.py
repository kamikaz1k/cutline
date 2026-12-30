"""Matched E02 runs on one remote GPU. No local training entrypoint."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..cadence.task import TASK, targets
from ..nemotune.fit import save, sha
from ..nemotune.task import CLASSES, objective, schedule
from .model import INPUT, VARIANTS, Head, Hints, Speech, teach

SEED = 71209
WARM = 4
JOINT = 2
EPOCHS = WARM + JOINT
FRAMES = 7560496
BOUND = 4608


def arrays(folder, rec, name):
    assert rec["file"] == name
    file = folder / name
    assert file.stat().st_size == rec["size"] and sha(file) == rec["sha256"]
    with np.load(file, allow_pickle=False) as f:
        return {key: f[key] for key in f}


def read_part(folder, rec, index):
    front, original, rapid = [arrays(folder, rec[key], f"{key}-{index:03d}.npz")
                              for key in ("front", "original", "rapid")]
    l = front["lengths"]
    assert np.array_equal(l, original["lengths"]) and np.array_equal(l, rapid["lengths"])
    n = int(l.sum())
    assert (l % 4 == 0).all() and (l > 0).all()
    q, s, k, e = (front[key] for key in ("front", "scale", "kind", "events"))
    assert q.dtype == np.int8 and s.dtype == np.float16
    assert q.shape == (n, 4, 320) and s.shape == (n, 4, 10)
    assert np.isfinite(s).all() and (s > 0).all()
    assert len(k) == len(l) and np.isin(k, (0, 1, 2)).all()
    assert (k[e[:, 0]] == 2).all()
    assert original["original"].shape == (n//4, 3, 5)
    assert original["original_hint"].shape == (n//4, 288)
    assert rapid["rapid"].shape == (n, 15, 5) and rapid["rapid_hint"].shape == (n, 128)
    return front, original, rapid


class Data:
    def __init__(self, n, device):
        self.device = device
        def empty(*dims, dtype=torch.int8):
            return torch.empty(dims, dtype=dtype, device=device)
        self.x = empty(n, 4, 320, dtype=torch.float16)
        self.y = empty(n, len(TASK))
        self.cached = empty(n, INPUT)
        self.old = empty(n//4, 3, 5, dtype=torch.float16)
        self.rapid = empty(n, 15, 5, dtype=torch.float16)
        self.old_hint = empty(n//4, 288)
        self.rapid_hint = empty(n, 128)
        self.w = torch.tensor(CLASSES, device=device)
        self.tasks = torch.tensor(TASK, device=device)
        self.tasks /= self.tasks.sum()

    def load(self, folder, parts):
        j = events = 0
        sizes, kinds = [], []
        for i, part in enumerate(parts):
            a, b, c = read_part(folder, part, i)
            lengths, labels = a["lengths"], a["events"]
            n = int(lengths.sum())
            sl = slice(j, j+n)
            slow = slice(j//4, (j+n)//4)
            q = torch.as_tensor(a["front"], device=self.device).float()
            s = torch.as_tensor(a["scale"], device=self.device).float()
            self.x[sl] = (q.view(*s.shape, 32) * s[..., None]).view_as(q)
            self.y[sl] = torch.from_numpy(targets(lengths, labels))
            self.old[slow] = torch.from_numpy(b["original"])
            self.rapid[sl] = torch.from_numpy(c["rapid"])
            self.old_hint[slow] = torch.from_numpy(b["original_hint"])
            self.rapid_hint[sl] = torch.from_numpy(c["rapid_hint"])
            sizes.extend(lengths.tolist())
            kinds.extend(a["kind"].tolist())
            j += n
            events += len(labels)
            if i % 3 == 0 or i+1 == len(parts):
                yield dict(loaded=len(sizes), shards=i+1)
        assert j == len(self.x)
        if j == FRAMES:
            assert events == 8268 and len(sizes) == 30768
        self.plan = []
        lens = np.array(sizes, np.int64)
        off = lens.cumsum() - lens
        assert np.all(off % 4 == 0)
        for a, b, width in schedule(lens, max_ticks=BOUND):
            col = np.arange(width)[None, :]
            valid = col < lens[a:b, None]
            index = off[a:b, None] + np.where(valid, col, 0)
            ix = torch.as_tensor(index, device=self.device)
            mask = torch.as_tensor(valid, device=self.device)
            kind = torch.tensor(kinds[a:b], device=self.device)
            dst = slice(int(off[a]), int(off[b-1] + lens[b-1]))
            self.plan.append((ix, mask, kind, dst))

    def precompute(self, net):
        for j, (ptr, valid, _, dst) in enumerate(self.plan, 1):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.cached[dst] = net(self.x[ptr])[valid].to(torch.int8)
            if j % 50 == 0 or j == len(self.plan):
                yield dict(cache=j, cache_total=len(self.plan))

    def loss(self, idx, name, net, head, hints):
        ptr, valid, kind, _ = self.plan[idx]
        truth = self.y[ptr].long().masked_fill(~valid[..., None], -100)
        slow = ptr[:, ::4] // 4
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device=="cuda"):
            features = net(self.x[ptr]) if net is not None else self.cached[ptr]
            logits, hidden = head(features)
            hint = (hints(hidden, valid, self.old_hint[slow], self.rapid_hint[ptr])
                    if name == "features" else 0.0)
        hard = objective(logits, truth, kind, self.w, self.tasks)
        kd = teach(name, logits, truth, kind, self.w, self.tasks,
                   self.old[slow] if name in ("original","both","features") else None,
                   self.rapid[ptr] if name in ("rapid","both","features") else None)
        return hard + 0.40 * kd + 0.018 * hint, hard.detach()


@torch.no_grad()
def reference(net, data, target, device):
    x = data.x[:len(target)].unsqueeze(0)
    altered = x.clone()
    k = 53
    altered[:, k:] = 0
    z = net(torch.cat((x, altered)))
    torch.testing.assert_close(z[0, :k], z[1, :k], atol=0.0, rtol=0.0)
    assert (z[0, k:] != z[1, k:]).any()
    truth = torch.as_tensor(target, device=device).reshape(len(target), -1).float()
    sim = float(F.cosine_similarity(z[0], truth).mean())
    assert sim > 0.99, sim
    return sim


def export(dest, record, name, epoch, net, head):
    tag = f"{name}-{epoch}"
    state = {"head": head.arrays()}
    if epoch > WARM:
        state["speech"] = net.arrays()
    for kind, values in state.items():
        assert all(np.isfinite(v).all() for v in values.values())
        path = dest / f"{tag}-{kind}.npz"
        with path.open("wb") as fp:
            np.savez(fp, **values)
        record["weights"][path.name] = sha(path)


def one_run(index, base, data, dest, record, commit, start):
    name = VARIANTS[index]
    torch.manual_seed(SEED)
    net = Speech(base).cuda()
    head = Head().cuda()
    head.normalize(data.cached[::97])
    hints = Hints().cuda()
    params = list(head.parameters()) + (list(hints.parameters()) if name == "features" else [])
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.015, fused=True)
    steps = len(data.plan)
    anneal = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0011, total_steps=EPOCHS*steps,
                                                pct_start=0.10, div_factor=9, final_div_factor=10)
    check = [layer["qkv"].detach().clone() for layer in net.layers]
    for epoch in range(1, EPOCHS+1):
        if epoch == WARM + 1:
            groups = [{"params": list(net.layers[i:i+2].parameters()), "lr": lr}
                      for i, lr in zip((0,2,4), (4e-6, 8e-6, 1.7e-5), strict=True)]
            encopt = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
            sch = torch.optim.lr_scheduler.OneCycleLR(encopt, max_lr=[g["lr"] for g in groups],
                                                      total_steps=JOINT*steps, pct_start=0.10,
                                                      div_factor=8, cycle_momentum=False)
        torch.manual_seed(SEED + epoch)
        order = np.random.default_rng(SEED + epoch).permutation(steps)
        joint = epoch > WARM
        since = time.monotonic()
        acc = torch.zeros(2, device="cuda")
        for j, i in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            if joint:
                encopt.zero_grad(set_to_none=True)
            loss, hard = data.loss(int(i), name, net if joint else None, head, hints)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            if joint:
                if epoch == WARM + 1 and j == 1:
                    assert all(p.grad is not None for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                encopt.step()
                sch.step()
            opt.step()
            anneal.step()
            acc += torch.stack((loss.detach(), hard))
            if j == 1 or j % 25 == 0 or j == steps:
                total, base_loss = (acc / j).tolist()
                assert math.isfinite(total) and math.isfinite(base_loss)
                done = (index * EPOCHS + epoch - 1) * steps + j
                msg = dict(variant=index+1, runs=len(VARIANTS), epoch=epoch, epochs=EPOCHS,
                           joint=int(joint), batch=j, batches=steps, loss=total, hard=base_loss,
                           step=done, steps=steps*EPOCHS*len(VARIANTS), seconds=time.monotonic()-start)
                yield msg
        record["epochs"].append({**msg, "name":name, "duration":time.monotonic()-since})
        if epoch in (WARM, EPOCHS):
            export(dest, record, name, epoch, net, head)
            if joint:
                changes = [float((p["qkv"]-v).detach().abs().max())
                           for p, v in zip(net.layers, check, strict=True)]
                assert min(changes) > 0
                record["changes"][name] = changes
            save(dest / "checkpoint.json", record)
            commit()


def run(root, spec, commit):
    begin = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_properties(0).total_memory > 70e9
    gpu = torch.cuda.get_device_name(0)
    yield dict(gpu=gpu, worker=1)
    root = Path(root)
    dest = root / spec["folder"]
    dest.mkdir(exist_ok=False)
    folder = root / "train"
    idx = folder / "index.json"
    assert sha(idx) == spec["index"]
    info = json.loads(idx.read_bytes())
    assert info["split"] == "train" and info["manifest"] == spec["manifest"]
    base = folder / "speech.npz"
    assert sha(base) == spec["base"] == info["base"]
    assert len(info["parts"]) == 121
    target = arrays(folder, info["reference"], "reference.npz")["reference"]
    data = Data(FRAMES, "cuda")
    yield from data.load(folder, info["parts"])
    net = Speech(base).cuda()
    sim = reference(net, data, target, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bf = reference(net, data, target, "cuda")
    yield dict(verified=1, fp32=sim, bf16=bf)
    yield from data.precompute(net)
    record = dict(spec=spec, gpu=gpu, fp32=sim, bf16=bf, seed=SEED, batches=len(data.plan),
                  epochs=[], changes={}, weights={}, cacheSeconds=time.monotonic()-begin)
    for i in range(len(VARIANTS)):
        yield from one_run(i, base, data, dest, record, commit, begin)
    record.update(seconds=time.monotonic()-begin, peak=torch.cuda.max_memory_allocated())
    save(dest / "worker.json", record)
    commit()
    yield {"finished": record}
