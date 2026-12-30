"""Same training clock and objective across the feature probes. One worker, no recognizer updates."""

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import Dataset, digest
from .fit import SEED, configure, parameters, save, store, train
from .model import Verifier, targets

# History always means predictions from a different training fold.
PROBES = {
    "early20": ("early",),
    "middle": ("mid",),
    "final": ("last",),
    "both": ("mid", "last"),
    "sound": ("mid", "last", "sound"),
    "cross": ("mid", "last", "scores"),
    "combined": ("mid", "last", "scores", "sound"),
}


class Probe(Verifier):
    def __init__(self, name, stats=None):
        super().__init__("all")
        self.groups = PROBES[name]
        self.variant = name
        self.project = nn.Linear(2200, 160)
        self.mean = torch.zeros(2200)
        self.scale = torch.zeros(2200)
        if "scores" in self.groups:
            self.mean[:40] = -8
            self.scale[:40] = 0.46
        if "early" in self.groups:
            mean, scale = stats["x"] if stats else (0.0, 0.05)
            self.mean[40:1960] = mean
            self.scale[40:1960] = scale
        if "mid" in self.groups:
            self.scale[40:1064] = 0.05
        if "last" in self.groups:
            self.scale[1064:2088] = 0.05
        if "sound" in self.groups:
            mean, scale = stats["sound"] if stats else (0.0, 0.05)
            self.mean[2088:] = mean
            self.scale[2088:] = scale * 1.5


class ProbeData(Dataset):
    """Order and clip resets are exactly the same as in the first experiment."""

    def __init__(self, ticks, device):
        self.device = device
        self.ticks = ticks

        def array(n):
            return torch.empty((1, ticks, n), device=device, dtype=torch.int8)

        self.x = array(1920)
        self.layers = array(2048)
        self.sound = array(112)
        self.y = array(12)
        self.scores = None
        self.shards = []
        self.early = False

    def load_probe(self, root, base, extra, folder, score_hash):
        import zstandard as zstd

        first = root / "train" / "index.json"
        second = root / "layers" / "index.json"
        assert digest(first) == base and digest(second) == extra
        original = json.loads(first.read_text())
        added = json.loads(second.read_text())
        assert added["base"] == base

        def payload(path, info):
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == info["sha256"]
            with zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as fin:
                return fin.read()

        off = 0
        for j, (p, q) in enumerate(zip(original["parts"], added["parts"], strict=True)):
            assert p["file"] == f"part-{j:03d}.npz.zst" and q["file"] == f"layers-{j:03d}.zst"
            z = payload(first.parent / p["file"], p)
            pair = payload(second.parent / q["file"], q)
            layer = np.frombuffer(pair, np.int8).reshape(-1, 2048).copy()
            assert len(layer) == q["ticks"]
            self.layers[0, off : off + len(layer)].copy_(torch.from_numpy(layer))
            end = off + len(layer)
            with np.load(io.BytesIO(z), allow_pickle=False) as group:
                for k in range(4):

                    def val(name, k=k, group=group):
                        return group[f"{k}_{name}"]

                    lens = val("lengths").astype(np.int32)
                    self.shards.append((off, lens, val("fold"), val("kind")))
                    n = int(lens.sum())
                    for key in ("x", "sound", "y"):
                        a = val(key)[0]
                        if key == "y":
                            labels = targets(lens, val("events"), val("phase"))[0]
                            a = np.concatenate([a, labels], axis=-1)
                        getattr(self, key)[0, off : off + n].copy_(torch.from_numpy(a))
                    off += n
            assert end == off
            if j % 4 == 0 or j == 124:
                yield {"loading": j + 1}
        assert off == self.ticks and len(self.shards) == 500
        source = root / folder / "out-of-fold.npy"
        assert digest(source) == score_hash
        with source.open("rb") as f:
            values = np.load(f, allow_pickle=False)
        assert values.shape == (2, self.ticks, 8, 5) and np.isfinite(values[0]).all()
        self.scores = torch.as_tensor(values[:1].copy(), device=self.device)

    def batch(self, plan, view, primary):
        assert not primary
        # There is only one cached Nemotron phase. Never pair it with shifted scores.
        ix, ok, kind = plan

        def select(v):
            return v[0].index_select(0, ix.reshape(-1)).reshape(*ix.shape, *v.shape[2:])

        x = torch.nn.functional.pad(select(self.x), (0, 128)) if self.early else select(self.layers)
        a = select(self.scores), x, select(self.sound)
        return a, torch.where(ok[:, :, None], select(self.y), -100).long(), kind


def run_probe(root, device, spec, commit):
    if not os.environ.get("MODAL_TASK_ID"):
        raise RuntimeError("Use the isolated worker")
    root = Path(root)
    configure(device)
    started = time.monotonic()
    folder = root / ("probe-" + spec["recipe"][:12])
    folder.mkdir(exist_ok=True)
    data = ProbeData(1890124, device)
    yield from data.load_probe(root, spec["index"], spec["layers"], spec["folder"], spec["oof"])
    plan = data.plan()
    stats = {k: data.normalize(k) for k in ("x", "sound")}
    seed = SEED + 333
    steps = len(plan) * 12
    meta = {
        "spec": spec,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": str(torch.__version__),
        "jobs": len(PROBES),
        "total": steps * len(PROBES),
        "secondsLoading": time.monotonic() - started,
    }
    yield {"worker": meta}
    for i, name in enumerate(PROBES):
        report = folder / (name + ".json")
        dest = folder / (name + ".npz")
        if report.exists():
            saved = json.loads(report.read_text())
            assert saved["spec"] == spec and saved["sha256"] == digest(dest)
            yield {"saved": name, "done": steps * (i + 1)}
            continue
        data.early = name == "early20"
        torch.manual_seed(seed)
        net = Probe(name, stats).to(device)
        hist = []
        for step in train(data, net, plan, 12, seed, name):
            done = steps * i + (step["epoch"] - 1) * len(plan) + step["batch"]
            yield {"job": i + 1, "jobs": len(PROBES), "total": meta["total"], "done": done, **step}
            if step["batch"] == len(plan):
                hist.append(step)
        assert len(hist) == 12
        doc = {
            "name": name,
            "spec": spec,
            "seed": seed,
            "epoch": 12,
            "history": hist,
            "parameters": parameters(net),
            "sha256": store(dest, net),
            "groups": PROBES[name],
        }
        save(report, doc)
        commit()
        yield {"saved": name, "done": steps * (i + 1)}
        del net
    meta.update(
        seconds=time.monotonic() - started,
        peakMiB=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    )
    save(folder / "worker.json", meta)
    commit()
    yield {"finished": meta}
