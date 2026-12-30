"""Compress training-only teacher logits and two intermediate representations for the student."""

import json
import time
import numpy as np
import torch
from torch.nn import functional as F

from .corpus import ROOT, digest, write
from .evaluate import load
from .states import Features
from .head import unpack
from .progress import report

DEST = ROOT / "teaching"
VERSION = "early-v1-128-160"


def fingerprint():
    selection = json.loads((ROOT / "early-head/selection.json").read_text())
    return dict(
        algorithm=VERSION,
        checkpoint=selection["digest"],
        split="train",
        order=digest(ROOT / "nemotron-80-train/summary.json"),
        manifest=digest(ROOT / "train.jsonl"),
    )


@torch.inference_mode()
def representation(net, x, channels):
    z = torch.clamp((x - net.mean) * net.scale, -6, 6)
    latent = net.norm(net.blocks(F.gelu(net.project(z))))
    logits = net.out(latent).reshape(*x.shape[:2], 3, 6)
    feats = torch.cat((z.index_select(-1, channels), latent), dim=-1)
    return logits.half(), torch.round(feats * 32).clamp(-127, 127).to(torch.int8)


def open_archive(data):
    if not data.labels or any(r["split"] != "train" for r in data.rows):
        raise ValueError("Never distill validation or test outputs")
    meta = json.loads((DEST / "summary.json").read_text())
    if any(meta[k] != v for k, v in fingerprint().items()) or len(meta["shards"]) != len(
        data.shards
    ):
        raise ValueError("Teacher checkpoint or ordering has changed")
    for j, sig in enumerate(meta["shards"]):
        if digest(DEST / f"teacher-{j:04}.npz") != sig:
            raise ValueError("Inconsistent teacher shard")

    def load_shard(j):
        with np.load(DEST / f"teacher-{j:04}.npz", allow_pickle=False) as f:
            if not np.array_equal(f["lengths"], data.shards[j][1]):
                raise ValueError("Soft targets out of order")
            return f["logits"], f["state"]

    return load_shard


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True, parents=True)
    data = Features("train")
    summary = DEST / "summary.json"
    if summary.exists():
        open_archive(data)
        print("Reusing verified training targets")
        return
    info, net = load("early-head")
    channels = torch.tensor(np.sort(np.random.default_rng(12732).choice(1024, 128, replace=False)))
    files = []
    total = len(data.rows)
    for j, (q, s, y, valid, offset) in enumerate(data.batches()):
        logits, vec = representation(net, unpack(q, s, "cpu"), channels)
        logits = logits.numpy()[valid]
        vec = vec.numpy()[valid]
        if not np.isfinite(logits).all() or vec.shape != (len(logits), 288):
            raise ValueError("Invalid teacher targets")
        dest = DEST / f"teacher-{j:04}.npz"
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, lengths=data.shards[j][1], logits=logits, state=vec)
        tmp.replace(dest)
        files.append(digest(dest))
        if (j + 1) % 10 == 0 or j + 1 == len(data.shards):
            n = offset + len(y)
            print(n, "/", total, "sec", round(time.monotonic() - start, 1), flush=True)
            report(soft_done=n, soft_total=total)
    rec = fingerprint()
    if rec["checkpoint"] != info["digest"]:
        raise ValueError("Changed teacher during distillation")
    write(
        summary,
        dict(**rec, channels=channels.tolist(), shards=files, seconds=time.monotonic() - start),
    )


if __name__ == "__main__":
    main()
