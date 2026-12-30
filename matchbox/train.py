"""Fine-tune the verified pretrained encoder on frame labels."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .augment import in_context, vary
from .data import example, records
from .model import MFCC, Matchbox, SPAN, RADIUS, pretrained
from .vocabulary import CLASSES
from .progress import Progress
from .features import FileFeatures, FeatureCache


def crop_start(labels, width, focus):
    """Keep an entire target region in most positive crops, with random context."""
    last = len(labels) - width
    if last <= 0:
        return 0
    if focus and random.random() < focus:
        hit = (labels > 0).nonzero().flatten()
        if hit.numel():
            # A random positive frame avoids fixed positions for the target.
            frame = int(hit[random.randrange(len(hit))])
            margin = min(70, (width - 1) // 2)
            lo = max(0, frame - width + 1 + margin)
            hi = min(last, frame - margin)
            if lo <= hi:
                return random.randint(lo, hi)
            return max(0, min(last, frame - width // 2))
    return random.randrange(last + 1)


def batch(examples, indices, width, training, focus=0.0):
    x, y, aux = [], [], []
    for index in indices:
        xi, yi, *teacher = examples[index]
        start = 0
        if training and len(yi) > width:
            start = crop_start(yi, width, focus)
        part = yi[start : start + width]
        stop = start + len(part) + SPAN - 1
        features = xi.crop(start, stop) if isinstance(xi, FileFeatures) else xi[:, start:stop]
        # End in the same silence as the original. Ignore padded outputs.
        if len(part) < width:
            features = torch.cat([features, features[:, -1:].expand(-1, width - len(part))], 1)
            part = F.pad(part, (0, width - len(part)), value=-100)
        x.append(features)
        y.append(part)
        if teacher:
            chars = teacher[0][start : start + width]
            aux.append(F.pad(chars, (0, width - len(chars)), value=-100))
        else:
            aux.append(torch.full_like(part, -100))
    x, y = torch.stack(x).float(), torch.stack(y).long()
    if training:
        # Modest cepstral perturbation, gain variation and time masking.
        x[:, 0, :] += torch.randn(len(x), 1) * 5
        x[:, 1:, :] += torch.randn(len(x), 63, 1) * 0.55
        for xi in x:
            if random.random() < 0.5:
                first = random.randrange(1, 58)
                xi[first : first + random.randint(1, 6)] = 0
            if random.random() < 0.35:
                first = random.randrange(xi.shape[-1] - 8)
                xi[:, first : first + random.randint(1, 8)] = xi.mean(-1, keepdim=True)
    return x, y, torch.stack(aux).long()


def build_features(args, train, dev, front, monitor):
    cache = FeatureCache(args.feature_cache, args.prepare / 'frames.f16' if args.prepare else None) if args.feature_cache else None
    cached = 0
    expected = (
        len(train)
        + len(dev)
        + sum(
            (args.augment if r["source"].startswith(("kokoro", "Qwen3")) else 0)
            + (args.real_copies if r["source"] == "Lameus/cleaned_cv" and r["events"] else 0)
            + (args.context_copies if r["source"] == "Lameus/collected_records" else 0)
            + (args.voice_copies if r["source"].startswith("Qwen3") else 0)
            + (args.interview_copies if r["source"] == "CORAAL/ATL" and r["events"] else 0)
            + (args.podcast_copies if r["source"] == "NaturalVoices" and r["events"] else 0)
            for r in train
        )
    )

    def encode(row, audio=None):
        nonlocal cached
        x, y = example(row, front, args.right, audio)
        if cache:
            item = cache.add(x)
            cached += 1
            if cached == expected or cached % 200 == 0:
                monitor.base["scratch_mib"] = round(cache.file.tell() / 2**20, 1)
                monitor.emit("loading", rows=cached, size=expected)
            return item, y.to(torch.int8)
        return (x.half(), y) if args.compact else (x, y)

    sets = [[encode(r) for r in rows] for rows in (train, dev)]
    if args.teacher:
        labels = {}
        for directory in args.data:
            if args.skip_podcast_teacher and directory.name == "podcast":
                continue
            path = directory / "characters.npz"
            if path.exists():
                manifest = directory / "train/index.jsonl"
                if manifest.exists():
                    check = directory / "characters.sha256"
                    if (
                        not check.is_file()
                        or check.read_text().strip()
                        != hashlib.sha256(manifest.read_bytes()).hexdigest()
                    ):
                        raise ValueError(
                            "Run scripts.nv_teacher --assemble again for the current training manifest"
                        )
                with np.load(path) as table:
                    labels.update(
                        {
                            name: torch.from_numpy(table[name]).to(torch.int8 if cache else torch.long)
                            for name in table.files
                        }
                    )
        available = 0
        for ix, row in enumerate(train):
            chars = labels.get(row["path"].stem)
            if chars is not None:
                x, y = sets[0][ix]
                if len(y) != len(chars):
                    raise ValueError("Stale teacher labels")
                sets[0][ix] = x, y, chars
                available += 1
        if available == 0:
            raise ValueError("Run matchbox.teacher before requesting auxiliary labels")
        print("teacher labels for", available, "clips", flush=True)
    rng = np.random.default_rng(args.seed)
    for _ in range(args.augment):
        for r in train:
            if r["source"].startswith(("kokoro", "Qwen3")):
                aug, wave = vary(r, rng)
                sets[0].append(encode(aug, wave))
    clean = [r for r in train if not r["events"] and r["seconds"] > 2.2]
    for copy in range(args.real_copies):
        for r in train:
            if r["source"] == "Lameus/cleaned_cv" and r["events"]:
                if copy % 2:
                    aug, wave = in_context(r, clean[int(rng.integers(len(clean)))], rng)
                else:
                    aug, wave = vary(r, rng)
                sets[0].append(encode(aug, wave))
    for copy in range(args.context_copies):
        for r in train:
            if r["source"] != "Lameus/collected_records":
                continue
            aug, wave = in_context(r, clean[int(rng.integers(len(clean)))], rng)
            sets[0].append(encode(aug, wave))
    for _ in range(args.voice_copies):
        for r in train:
            if r["source"].startswith("Qwen3"):
                aug, wave = vary(r, rng)
                sets[0].append(encode(aug, wave))
    for _ in range(args.interview_copies):
        for r in train:
            if r["source"] == "CORAAL/ATL" and r["events"]:
                aug, wave = vary(r, rng)
                sets[0].append(encode(aug, wave))
    for _ in range(args.podcast_copies):
        for r in train:
            if r["source"] == "NaturalVoices" and r["events"]:
                aug, wave = vary(r, rng)
                sets[0].append(encode(aug, wave))
    if args.compact:
        # Length grouping avoids wasting memory and compute on padded dev frames.
        sets[1].sort(key=lambda item: len(item[1]))
    return cache, sets


def optimizer(model, args):
    opt = torch.optim.AdamW(
        [
            {"params": model.blocks.parameters(), "lr": 0.0025 * args.lr_scale},
            {"params": model.head.parameters(), "lr": 0.008 * args.lr_scale},
        ],
        weight_decay=0.001,
    )
    aux_head = None
    if args.teacher:
        aux_head = torch.nn.Conv1d(128, 29, 1).to(args.device)
        opt.add_param_group({"params": aux_head.parameters(), "lr": 0.006})
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00012 * args.lr_scale
    )
    weight = torch.tensor([1.0] + [4.0] * (len(CLASSES) - 1), device=args.device)
    return opt, aux_head, sched, weight


def run_batches(model, aux_head, opt, weight, examples, order, args, training, monitor, epoch, profile=None):
    """Preserve update order, but allow CPU to prepare input before reading a GPU scalar."""
    if args.gate_loss and training:
        from .early_loss import gate_loss, windows

    pending = []
    total = tp = fp = fn = 0
    overlap = training and args.pipeline
    nonblocking = overlap and args.device == "mps"

    def collect():
        nonlocal total
        i, count, value = pending.pop(0)
        step_loss = value.item()
        total += step_loss * count
        monitor.step(
            epoch, training, i // args.batch + 1, total / (i + count),
            step_loss, opt.param_groups[0]["lr"],
        )

    for i in range(0, len(order), args.batch):
        if profile is not None:
            t0 = time.perf_counter()
        ids = order[i : i + args.batch]
        width = (
            args.width
            if training
            else ((max(len(examples[j][1]) for j in ids) + 127) // 128) * 128
        )
        x, y, aux = batch(examples, ids, width, training, args.focus)
        if training and args.gate_loss:
            plan = windows(y, args.right)
        if profile is not None:
            t1 = time.perf_counter()
        if pending:
            collect()
        if profile is not None:
            t2 = time.perf_counter()
        x, y = x.to(args.device, non_blocking=nonblocking), y.to(args.device, non_blocking=nonblocking)
        with torch.set_grad_enabled(training):
            if training and args.teacher:
                hidden = model.blocks(x)[:, :, RADIUS:-RADIUS]
                scores = model.head(hidden)
            else:
                scores = model(x)
            loss = F.cross_entropy(scores, y, weight=weight)
            if training and args.gate_loss:
                loss = loss + args.gate_loss * gate_loss(scores, y, plan)
            if training and args.teacher:
                character_loss = F.cross_entropy(
                    aux_head(hidden), aux.to(args.device, non_blocking=nonblocking), reduction="sum"
                )
                loss = loss + args.teacher * character_loss / (aux != -100).sum().clamp_min(1).item()
            if training:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
        if profile is not None:
            t3 = time.perf_counter()
        pending.append((i, len(ids), loss.detach()))
        if not overlap or i + len(ids) == len(order):
            collect()
        if profile is not None:
            profile.append((t1-t0, t2-t1, t3-t2, time.perf_counter()-t3))
        if not training:
            pos = scores.softmax(1)[:, 0] < 0.35
            tp += (pos & (y > 0)).sum().item()
            fp += (pos & (y == 0)).sum().item()
            fn += (~pos & (y > 0)).sum().item()
    return total, tp, fp, fn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", default=[Path("artifacts/matchbox/kokoro")])
    p.add_argument("--output", type=Path, default=Path("models/matchbox/pilot.pt"))
    p.add_argument("--right", type=int, default=30, help="future frames at 10 ms stride")
    p.add_argument(
        "--resume-weights",
        type=Path,
        help="Transfer a compatible trained head and all encoder weights",
    )
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument(
        "--gate-loss",
        type=float,
        default=0,
        help="Optional pooled loss on early positive and hard background windows",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Store MFCC features in half precision between batches",
    )
    p.add_argument(
        "--focus",
        type=float,
        default=0.0,
        help="Probability of a target-centered crop on long clips",
    )
    p.add_argument(
        "--podcast-copies",
        type=int,
        default=0,
        help="Augmented copies per positive podcast clip",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=2718)
    p.add_argument("--device", default="cpu")
    p.add_argument("--width", type=int, default=256)
    p.add_argument(
        "--teacher",
        type=float,
        default=0,
        help="weight for training-only character loss",
    )
    p.add_argument(
        "--skip-podcast-teacher",
        action="store_true",
        help="Use the original character labels only, even when the podcast cache is ready",
    )
    p.add_argument(
        "--interview-copies",
        type=int,
        default=0,
        help="Augmented ATL positives per source clip",
    )
    p.add_argument("--voice-copies", type=int, default=0)
    p.add_argument(
        "--agc",
        action="store_true",
        help="Causal RMS compensation for the detector input",
    )
    p.add_argument("--normalize", action="store_true", help="center and level each analysis frame")
    p.add_argument("--context-copies", type=int, default=0)
    p.add_argument(
        "--augment",
        type=int,
        default=0,
        help="augmented copies per synthetic training clip",
    )
    p.add_argument(
        "--real-copies",
        type=int,
        default=0,
        help="extra varied human positive examples per clip",
    )
    p.add_argument("--train-per-voice", type=int, default=0, help="optional Kokoro run cutoff")
    p.add_argument("--dev-per-voice", type=int, default=0)
    p.add_argument("--progress", type=Path, help="Optional live aggregate JSON")
    p.add_argument(
        "--feature-cache",
        type=Path,
        help="Read half-precision features from a scratch file, keeping only crops in RAM",
    )
    p.add_argument(
        "--gpu-limit-mib",
        type=int,
        default=0,
        help="Optional PyTorch Metal allocator ceiling for this process",
    )
    p.add_argument("--pipeline", action="store_true", help="Prepare one CPU batch ahead of reporting the previous GPU step")
    reuse = p.add_mutually_exclusive_group()
    reuse.add_argument("--prepare", type=Path, help="Build a reusable feature directory and exit")
    reuse.add_argument("--prepared", type=Path, help="Read a checked feature directory")
    args = p.parse_args()
    if (args.prepare or args.prepared) and not args.feature_cache:
        p.error("Shared features require --feature-cache")
    if not 0 <= args.right < SPAN:
        p.error("Invalid lookahead")
    if not 0 <= args.focus <= 1 or args.lr_scale <= 0 or args.podcast_copies < 0:
        p.error("Invalid sampling or optimization setting")
    if not 0 <= args.gate_loss <= 1:
        p.error("Expected a gate loss weight between zero and one")
    if args.gate_loss:
        from .early_loss import windows

        windows(torch.zeros((1, args.width), dtype=torch.long), args.right)
    if args.gpu_limit_mib:
        if args.device != "mps" or args.gpu_limit_mib < 1:
            p.error("A GPU ceiling needs a positive MiB count and the MPS device")
        recommended = torch.mps.recommended_max_memory()
        torch.mps.set_per_process_memory_fraction(min(1.0, args.gpu_limit_mib * 2**20 / recommended))
    if args.feature_cache:
        args.compact = True
    monitor = Progress(args)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    state = pretrained()
    front = MFCC(state, args.normalize)
    front.agc = args.agc
    model = Matchbox()
    if args.resume_weights:
        saved = torch.load(args.resume_weights, map_location="cpu", weights_only=True)
        if (
            saved["classes"] != CLASSES
            or saved["right"] != args.right
            or saved.get("agc", False) != args.agc
            or saved.get("normalize", False) != args.normalize
        ):
            p.error("Checkpoint vocabulary, lookahead and preprocessing must match")
        if args.output.resolve() == args.resume_weights.resolve():
            p.error("Choose a separate output path")
        model.load_state_dict(saved["weights"], strict=True)
    else:
        model.initialize(state)
    model.to(args.device)
    print(
        "params",
        sum(w.numel() for w in model.parameters()),
        "transferred",
        sum(w.numel() for w in model.blocks.parameters()),
        flush=True,
    )
    start = time.monotonic()
    train, dev = [[r for root in args.data for r in records(root, split)] for split in ("train", "dev")]

    def within(row, limit):
        return (
            not limit
            or not row["source"].startswith("kokoro")
            or int(row["path"].stem.split("-")[-1]) < limit
        )

    train = [r for r in train if within(r, args.train_per_voice)]
    dev = [r for r in dev if within(r, args.dev_per_voice)]
    # A deterministic slice for epoch selection only. All dev calls are
    # still used by the independent policy selection pass.
    dev = [
        r
        for i, r in enumerate(dev)
        if r["source"] not in {"CORAAL/DCB", "NaturalVoices"} or r["events"] or i % 10 == 0
    ]
    for key in ("path", "speaker"):

        def values(rows):
            return {r[key].resolve() if key == "path" else r[key] for r in rows if r[key] is not None}

        if values(train) & values(dev):
            raise ValueError(f"Shared {key} across splits")
    if not train or not dev:
        p.error("Both train and dev clips are needed")
    print("train", len(train), "dev", len(dev), flush=True)

    if args.prepare or args.prepared:
        from . import prepared
    if args.prepared:
        cache, sets = prepared.for_training(args, train, dev, build_features)
        monitor.base["prepared_mib"] = round((args.prepared / "frames.f16").stat().st_size / 2**20, 1)
        print("Reusing checked features", args.prepared, flush=True)
    else:
        if args.prepare:
            fingerprint = prepared.key(args, train, dev, build_features)
            args.prepare.mkdir(parents=True, exist_ok=False)
            generator = torch.random.get_rng_state()
            python_state = random.getstate()
        cache, sets = build_features(args, train, dev, front, monitor)
        if args.prepare:
            if random.getstate() != python_state or not torch.equal(generator, torch.random.get_rng_state()):
                raise ValueError("Feature preparation changed the training RNG")
            cache.close()
            if prepared.key(args, train, dev, build_features) != fingerprint:
                raise ValueError("Inputs changed during preparation")
            prepared.write(args.prepare, fingerprint, sets)
            return
    print(
        "examples",
        len(sets[0]),
        "loaded",
        round(time.monotonic() - start, 2),
        "s",
        flush=True,
    )
    opt, aux_head, sched, weight = optimizer(model, args)
    history = []
    best = -1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    monitor.setup(len(sets[0]), len(sets[1]))
    monitor.history = history
    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        stats = {"epoch": epoch}
        for training, examples in zip((True, False), sets):
            model.train(training)
            order = list(range(len(examples)))
            if training:
                random.shuffle(order)
            result = run_batches(model, aux_head, opt, weight, examples, order, args, training, monitor, epoch)
            total, tp, fp, fn = result
            stats["train_loss" if training else "dev_loss"] = round(total / len(order), 5)
        sched.step()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        stats.update(dev_frame_f1=round(f1, 5), seconds=round(time.monotonic() - t0, 2))
        if args.device == "mps" and args.gpu_limit_mib:
            torch.mps.empty_cache()
        history.append(stats)
        if f1 > best:
            best = f1
            torch.save(
                dict(
                    weights=model.state_dict(),
                    classes=CLASSES,
                    right=args.right,
                    normalize=args.normalize,
                    agc=args.agc,
                    podcast_supervision=any(r["source"] == "NaturalVoices" for r in train),
                    research_interviews=any(r["source"] == "CORAAL/ATL" for r in train),
                    human_supervision=any(r["source"] == "Lameus/cleaned_cv" for r in train),
                    frontend={
                        k.removeprefix("preprocessor.featurizer."): v
                        for k, v in state.items()
                        if k.startswith("preprocessor.")
                    },
                    epoch=epoch,
                ),
                args.output,
            )
        print(json.dumps(stats), flush=True)
        args.output.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    args=vars(args),
                    train_count=len(train),
                    dev_count=len(dev),
                    history=history,
                    wall_s=time.monotonic() - start,
                ),
                default=str,
                indent=2,
            )
        )

    if cache:
        cache.close()
    monitor.finish()


if __name__ == "__main__":
    main()
