"""One private GPU. Keep the speech model cached during the classifier warmup."""

import time
from pathlib import Path

import numpy as np
import torch

from ..nemotune.encoder import DEPTH, load_encoder, reference
from ..nemotune.fit import checkpoint, save, sha
from ..nemotune.task import CLASSES, objective, schedule
from .task import TASK, DetectorHead, encode, targets

SEED = 20619
WARM = 5
JOINT = 7
SNAPSHOTS = (8, 12)


class Data:
    def __init__(self, folder, info, device):
        n = info["frames"]
        self.x = torch.empty((n, 1024), device=device, dtype=torch.float16)
        self.y = torch.empty((n, len(TASK)), device=device, dtype=torch.int8)
        lengths = []
        kinds = []
        start = events = 0
        for i, rec in enumerate(info["parts"]):
            assert rec["file"] == f"prefix-{i:03d}.npz"
            src = folder / rec["file"]
            assert sha(src) == rec["sha256"]
            with np.load(src, allow_pickle=False) as f:
                q, s, l, k, e = (f[x] for x in ("q", "s", "lengths", "kind", "events"))
            assert q.dtype == np.int8 and s.dtype == np.float16
            assert q.shape == (4 * int(l.sum()), 1024) and s.shape == (len(q), 32)
            assert (
                len(l) == len(k) and np.isin(k, [0, 1, 2]).all() and all(k[j] == 2 for j in e[:, 0])
            )
            assert np.isfinite(s).all() and s.min() > 0
            sl = slice(start, start + len(q))
            qd = torch.as_tensor(q, device=device).view(len(q), 32, 32)
            sd = torch.as_tensor(s, device=device)
            self.x[sl] = (qd.float() * sd[:, :, None]).view(-1, 1024).half()
            self.y[sl].copy_(torch.from_numpy(targets(4 * l, e)))
            lengths.extend(map(int, l))
            kinds.extend(map(int, k))
            start += len(q)
            events += len(e)
        assert n == start == 7560496 and events == 8268 and len(lengths) == 30768
        assert all(block.isfinite().all() for block in self.x.split(131072))
        lens = np.asarray(lengths)
        off = lens.cumsum() - lens
        self.plan = []
        for a, b, width in schedule(lengths, max_ticks=3584):
            col = np.arange(width)[None]
            valid = col < lens[a:b, None]
            ptr = off[a:b, None] + np.where(valid, col, 0)
            span = slice(int(off[a]), int(off[b - 1] + lens[b - 1]))
            self.plan.append(
                (
                    span,
                    torch.as_tensor(ptr, device=device),
                    torch.as_tensor(valid, device=device),
                    torch.as_tensor(kinds[a:b], device=device),
                )
            )
        self.weights = torch.tensor(CLASSES, device=device)
        self.tasks = torch.tensor(TASK, device=device)
        self.tasks /= self.tasks.sum()
        self.quad = torch.arange(4, device=device)

    def expand(self, x):
        return (x[..., None] * 4 + self.quad).flatten(1, 2)

    def cache(self, net):
        device = self.x.device
        n = len(self.x)
        self.f = torch.empty((n, 1024), device=device, dtype=torch.float16)
        self.s = torch.empty((n // 4, 4096), device=device, dtype=torch.float16)
        net.eval()
        for i, (sl, p, m, _) in enumerate(self.plan, 1):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fast, slow = encode(net, self.x[self.expand(p)].float())
                self.f[sl.start * 4 : sl.stop * 4] = fast.reshape(*m.shape, 4, 1024)[m].flatten(
                    0, 1
                )
                self.s[sl] = slow[m]
            if i % 20 == 0 or i == len(self.plan):
                yield {"cache": i, "cache_total": len(self.plan)}

    def step(self, idx, head, net):
        _, ptr, valid, kind = self.plan[idx]
        quad = self.expand(ptr)
        y = self.y[quad].long().masked_fill(~valid.repeat_interleave(4, 1)[..., None], -100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if net is None:
                features = self.f[quad], self.s[ptr]
            else:
                features = encode(net, self.x[quad].float())
            z = head(*features)
        return objective(z, y, kind, self.weights, self.tasks)


def run(root, spec, commit):
    begin = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_properties(0).total_memory > 70e9
    torch.set_float32_matmul_precision("highest")
    root = Path(root)
    dest = root / spec["folder"]
    dest.mkdir(exist_ok=False)
    folder = root / "train"
    gpu = torch.cuda.get_device_name(0)
    yield {"gpu": gpu, "online": 1}
    import json

    index = folder / "index.json"
    assert sha(index) == spec["index"] and sha(root / "base.safetensors") == spec["base"]
    info = json.loads(index.read_bytes())
    assert (
        info["input"]["split"] == "train"
        and info["manifest"] == spec["manifest"]
        and info["model"] == spec["base"]
    )
    net = load_encoder(root / "base.safetensors", "cuda")
    assert sha(folder / "reference.npz") == spec["ref"]
    with np.load(folder / "reference.npz", allow_pickle=False) as f:
        fp = reference(net, f)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf = reference(net, f)
    assert (
        min(v["mean"] for v in fp.values()) > 0.992 and min(v["mean"] for v in bf.values()) > 0.975
    )
    total = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert total == 604545024
    yield {"verified": 1, "encoder": total, "fp32": fp, "bf16": bf}
    data = Data(folder, info, "cuda")
    batches = len(data.plan)
    yield {"cache_total": batches, "loaded": 1, "load_seconds": time.monotonic() - begin}
    yield from data.cache(net)
    head = DetectorHead().cuda()
    head.normalize(data.f[::97], data.s[::23])
    with torch.no_grad():
        # Prefix replacement on the actual GPU in inference mode before learning.
        head.eval()
        x = data.x[:128].unsqueeze(0).float()
        other = x.clone()
        other[:, 73:] = 0
        z = head(*encode(net, torch.cat((x, other))))
        torch.testing.assert_close(z[0, :73], z[1, :73], atol=1e-4, rtol=1e-5)
        assert float((z[0, 73:] - z[1, 73:]).abs().max()) > 0.001
    head.train()
    base = [layer.self_attn.linear_q.weight.detach().half().cpu().numpy() for layer in net.layers]
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.015, fused=True)
    schedule_head = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.00125,
        total_steps=(WARM + JOINT) * batches,
        pct_start=0.09,
        div_factor=8.0,
        final_div_factor=20.0,
    )
    record = {
        "spec": spec,
        "gpu": gpu,
        "fp32": fp,
        "bf16": bf,
        "encoder": total,
        "head": sum(p.numel() for p in head.parameters()),
        "seed": SEED,
        "batches": batches,
        "epochs": [],
        "changes": {},
        "weights": {},
        "unchanged": 73,
        "warmupStart": time.monotonic() - begin,
    }
    for epoch in range(1, WARM + JOINT + 1):
        if epoch == WARM + 1:
            del data.f, data.s
            torch.cuda.empty_cache()
            groups = [
                {"params": list(net.layers[i : i + 8].parameters()), "lr": lr}
                for i, lr in zip((0, 8, 16), (7e-6, 1.2e-5, 1.8e-5), strict=True)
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
            net.train()
        joint = epoch > WARM
        step = epoch - WARM if joint else epoch
        epochs = JOINT if joint else WARM
        phase = 2 if joint else 1
        torch.manual_seed(SEED + epoch)
        order = np.random.default_rng(SEED + epoch).permutation(batches)
        acc = torch.zeros((), device="cuda")
        gsum = torch.zeros((), device="cuda")
        torch.cuda.synchronize()
        start = time.monotonic()
        for j, i in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            if joint:
                encopt.zero_grad(set_to_none=True)
            loss = data.step(int(i), head, net if joint else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
            if joint:
                if j == 1 and step == 1:
                    assert all(p.grad is not None for p in net.parameters())
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                gsum += grad.detach()
                encopt.step()
                schedule_net.step()
            opt.step()
            schedule_head.step()
            acc += loss.detach()
            if j == 1 or j % 20 == 0 or j == batches:
                mean = float(acc) / j
                gn = float(gsum) / j
                assert np.isfinite(mean + gn)
                seconds = time.monotonic() - start
                rate = j / seconds
                done = (step - 1) * batches + j
                yield {
                    "phase": phase,
                    "epoch": step,
                    "epochs": epochs,
                    "batch": j,
                    "batches": batches,
                    "done": done,
                    "total": batches * epochs,
                    "all_done": (epoch - 1) * batches + j,
                    "all_total": batches * (WARM + JOINT),
                    "loss": mean,
                    "grad": gn,
                    "rate": rate,
                    "estimate": (epochs * batches - done) / rate,
                    "peak": torch.cuda.max_memory_allocated() / 1e9,
                }
        record["epochs"].append(
            {"phase": phase, "epoch": epoch, "loss": mean, "grad": gn, "seconds": seconds}
        )
        if epoch in SNAPSHOTS:
            name = f"step{epoch}"
            hashes, changes = checkpoint(dest, name, head, net, base)
            assert len(changes) == DEPTH
            record["weights"].update(hashes)
            record["changes"][name] = changes
            save(dest / "worker.json", record)
            commit()
            yield {"checkpoint": name, "minutes": (time.monotonic() - begin) / 60}
    record["seconds"] = time.monotonic() - begin
    record["peak"] = torch.cuda.max_memory_allocated() / 1e9
    save(dest / "worker.json", record)
    commit()
    yield {"finished": record, "minutes": record["seconds"] / 60, "trained": 1, "phase": 3}
