"""Run chunk-masked speech recognition. Save only target triggers and optional encoder features."""

import argparse
import json
import time

import numpy as np
import mlx.core as mx

from . import nemotron as engine
from .corpus import ROOT, MODEL, dataset, audio, digest, write
from .progress import report
from .tokens import steps, recognize


def pack(features, lengths):
    h = mx.stack(features, axis=2).astype(mx.float32)
    norm = mx.maximum(mx.max(mx.abs(h), axis=-1, keepdims=True) / 127, 1e-6)
    values = mx.round(h / norm).astype(mx.int8)
    scale = norm.astype(mx.float16)
    mx.eval(values, scale)
    q, s = np.asarray(values), np.asarray(scale)
    if not np.isfinite(s).all() or not (s > 0).all():
        raise ValueError("Invalid encoder state")
    return tuple(np.concatenate([a[i, :n] for i, n in enumerate(lengths)]) for a in (q, s))


def batch(net, decoder, inputs, chunk, cache, decode):
    waves = [audio(r) for r in inputs]
    lengths = [steps(len(x)) for x in waves]
    t = max(lengths)
    mels = mx.concatenate([engine.mel(net, x, t) for x in waves])
    features = [] if cache else None
    enc = engine.encode(net, mels, chunk, features)
    if decode:
        prompt = net.apply_prompt(enc, "en-US")
        ids, _ = decoder(prompt, lengths)
        records = [
            dict(id=r["id"], **recognize(tokens, decoder.vocab, n, chunk))
            for tokens, n, r in zip(ids, lengths, inputs, strict=True)
        ]
    else:
        records = [dict(id=r["id"]) for r in inputs]
    tensors = pack(features, lengths) if cache else ()
    return records, tensors


def run(net, decoder, split, chunk):
    cache = chunk == 1
    decode = split != "train"
    src = ROOT / (split + ".jsonl")
    rows = sorted(dataset(split), key=lambda r: steps(r["samples"]))
    # Shorter clips are deliberately first. Work remaining is much closer
    # to the number of encoder frames than the number of recordings.
    prefix = np.cumsum([0] + [steps(r["samples"]) for r in rows])
    out = ROOT / f"nemotron-{chunk * 80}-{split}"
    out.mkdir(exist_ok=True, parents=True)
    print("Starting", out, len(rows), flush=True)
    stamp = dict(
        split=split,
        manifest=digest(src),
        chunk_frames=chunk,
        layers=[16, 24] if cache else [],
        model_sha256="1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5",
        algorithm="causal-v1",
    )
    lock = out / "inputs.json"
    if lock.exists() and json.loads(lock.read_text()) != stamp:
        raise ValueError("Inputs changed")
    write(lock, stamp)
    begin = time.monotonic()
    elapsed = 0.0
    frames = 0
    done = 0
    full = []
    groups = []
    j = 0
    while j < len(rows):
        # Similar durations minimize zero-padding. Bound memory on long clips.
        n = steps(rows[min(j + 23, len(rows) - 1)]["samples"])
        size = min(24, max(1, 1152 // n))
        groups.append(rows[j : j + size])
        j += size
    status = dict(
        phase=1 if split == "dev" else 2 if split == "test" else 3,
        chunk=chunk * 80,
        total=len(rows),
        batches=len(groups),
    )
    report(**status, done=0, batch=0, elapsed=0, eta=0)
    for i in range(0, len(groups), 8):
        shard = out / f"events-{i:05}.json"
        states = out / f"states-{i:05}.npz"
        batches = groups[i : i + 8]
        clips = [r for b in batches for r in b]
        keys = [r["id"] for r in clips]
        if shard.exists():
            rec = json.loads(shard.read_text())
            if [e["id"] for e in rec["alerts"]] != keys or (
                cache and rec["state_sha256"] != digest(states)
            ):
                raise ValueError("Invalid resumable data")
        else:
            q, s, events = [], [], []
            cost = 0.0
            for k, b in enumerate(batches, 1):
                start = time.monotonic()
                partial, tensors = batch(net, decoder, b, chunk, cache, decode)
                cost += time.monotonic() - start
                events.extend(partial)
                if cache:
                    q.append(tensors[0])
                    s.append(tensors[1])
                if k % 2 == 0 or k == len(batches):
                    count = done + len(events)
                    secs = elapsed + cost
                    report(
                        **status,
                        done=count,
                        batch=i + k,
                        elapsed=secs,
                        eta=secs * float((prefix[-1] - prefix[count]) / prefix[count]),
                    )
            rec = dict(alerts=events, seconds=cost)
            if cache:
                temp = states.with_suffix(".partial")
                with temp.open("wb") as f:
                    np.savez(
                        f,
                        values=np.concatenate(q),
                        scales=np.concatenate(s),
                        lengths=np.array([steps(r["samples"]) for r in clips], dtype=np.int32),
                    )
                temp.replace(states)
                rec.update(state_sha256=digest(states))
            write(shard, rec)
        full.extend(rec["alerts"])
        elapsed += rec["seconds"]
        frames += sum(steps(r["samples"]) for r in clips)
        done += len(clips)
        print(
            out.name,
            done,
            "/",
            len(rows),
            "seconds",
            round(time.monotonic() - begin, 1),
            "peak MiB",
            round(mx.get_peak_memory() / 2**20),
            flush=True,
        )
    if len({r["id"] for r in full}) != len(rows):
        raise ValueError("Repeated recording")
    if decode:
        write(out / "predictions.json", full)
    summary = dict(
        **stamp,
        clips=done,
        batches=len(groups),
        seconds=elapsed,
        audio_seconds=sum(r["samples"] for r in rows) / 16000,
        frames=frames,
        peak_mib=mx.get_peak_memory() / 2**20,
    )
    saved = out / "summary.json"
    if saved.exists():
        previous = json.loads(saved.read_text())
        if any(summary[k] != previous[k] for k in summary if k not in ("peak_mib", "seconds")):
            raise ValueError("Feature provenance differs from the original extraction")
        summary = previous
    else:
        write(saved, summary)
    print("Complete", summary, flush=True)
    report(**status, done=done, batch=len(groups), elapsed=elapsed, eta=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "dev", "test"))
    p.add_argument("--ms", type=int, nargs="+", choices=(80, 320), default=[80])
    args = p.parse_args()
    if args.split == "train" and args.ms != [80]:
        p.error("Only the 80 ms stream is used for training features")
    if (
        digest(MODEL / "model.safetensors")
        != "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5"
    ):
        raise ValueError("Different ASR checkpoint")
    net = engine.load()
    decoder = engine.Greedy(net)
    for ms in args.ms:
        run(net, decoder, args.split, ms // 80)


if __name__ == "__main__":
    main()
