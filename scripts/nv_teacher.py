"""Prepare train-only speech supervision and a second timing reference for auditing.

Use the existing Wav2Vec2 model on the Mac CPU or GPU. Only the training split gets
teacher tensors. Process equal-length waveforms together with no batch padding.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from matchbox.corpora import Aligner
from matchbox.teacher import character_frames
from .nv_label import audio, grouped, input_rows
from .nv_select import PLAN, digest, key, part_file, save
from .nv_transfer import BASE, PARTS
from .nv_dataset import ROOT


def reference_file(i):
    return BASE / f"ctc-{i}.json"


def train_file(i):
    return BASE / f"spikes-{i}.npz"


def save_teacher(output, labels):
    tmp = output.with_suffix(".pending.npz")
    np.savez_compressed(tmp, **labels)
    tmp.replace(output)


@torch.inference_mode()
def prepare(i, aligner, rows, plan_sha, batch):
    if reference_file(i).is_file():
        prior = json.loads(reference_file(i).read_text())
        if prior["plan"] != plan_sha or prior["spikes"] != digest(train_file(i)):
            raise ValueError("Stale timing reference")
        print("Verified", i, flush=True)
        return
    todo = [r for r in rows if r["split"] == "train" or r["kind"] == "target"]
    labels = {}
    ctc = {}
    start = time.monotonic()
    n = 0
    print("Starting teacher", i, len(todo), flush=True)
    for group in grouped(todo, batch):
        x = np.stack([audio(r) for r in group])
        logits, _ = aligner.model(torch.from_numpy(x).to(aligner.device))
        logp = logits.cpu().log_softmax(-1)
        for row, prob in zip(group, logp, strict=True):
            k = key(row)
            if row["split"] == "train":
                labels[k] = character_frames(prob.argmax(-1).numpy(), math.ceil(x.shape[-1] / 160))
            if row["kind"] == "target":
                ctc[k] = aligner.align(prob, row["text"])
        n += len(group)
        if n % 150 < len(group) or n == len(todo):
            if aligner.device == "mps":
                torch.mps.empty_cache()
            print(
                "Teacher",
                i,
                n,
                len(todo),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    save_teacher(train_file(i), labels)
    save(
        reference_file(i),
        (
            json.dumps(
                dict(plan=plan_sha, spikes=digest(train_file(i)), ctc=ctc, device=aligner.device)
            )
            + "\n"
        ).encode(),
    )


def combine(folder):
    file = folder / "train" / "index.jsonl"
    records = [json.loads(line) for line in file.read_text().splitlines()]
    if any(r["split"] != "train" for r in records):
        raise ValueError("Only training data may receive auxiliary labels")
    wanted = {Path(r["audio"]).stem: math.ceil(round(r["seconds"] * 16000) / 160) for r in records}
    teacher = {}
    plan_sha = digest(PLAN)
    for i in json.loads((folder / "audit.json").read_text())["parts"]:
        info = json.loads(reference_file(i).read_text())
        if info["plan"] != plan_sha or info["spikes"] != digest(train_file(i)):
            raise ValueError("Wrong teacher cache")
        with np.load(train_file(i)) as archive:
            for k in archive.files:
                if k in wanted:
                    teacher[k] = archive[k]
    if teacher.keys() != wanted.keys() or len(teacher) != len(records):
        raise ValueError("Training key mismatch")
    if any(len(teacher[k]) != n for k, n in wanted.items()):
        raise ValueError("Training length mismatch")
    dest = folder / "characters.npz"
    save_teacher(dest, teacher)
    print("Saved", len(teacher), "training-only items", dest)
    (folder / "characters.sha256").write_text(hashlib.sha256(file.read_bytes()).hexdigest() + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", type=int, nargs="*")
    p.add_argument(
        "--assemble",
        type=Path,
        nargs="?",
        const=ROOT,
        help="Write char targets for a completed training manifest",
    )
    p.add_argument("--wait-minutes", type=int, default=0)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = p.parse_args()
    if any(i not in range(len(PARTS)) for i in args.parts) or (not args.parts and not args.assemble):
        p.error("Supply part numbers or --assemble")
    if args.parts:
        torch.set_num_threads(args.threads)
        model = Aligner(args.device)
        print("Teacher device", args.device, flush=True)
        plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
        plan_sha = digest(PLAN)
        for i in args.parts:
            deadline = time.monotonic() + 60 * args.wait_minutes
            while not part_file(i).exists() and time.monotonic() < deadline:
                time.sleep(5)
            prepare(i, model, input_rows(i, plan, plan_sha), plan_sha, args.batch)
    if args.assemble:
        combine(args.assemble)


if __name__ == "__main__":
    main()
