"""Score weight-only compression with unchanged thresholds and a held-out device timer."""

import argparse
import json
import time

import mlx.core as mx
import numpy as np
from . import nemotron as engine
from .bench import sample, time_stream
from .compress import load_reduced, weight_bytes, DEST
from .corpus import ROOT, write, audio, digest
from .direct import batch_margin, load_head, USE_TEXT
from .fast import CachedEncoder
from .gate import apply, merge
from .progress import report
from .score import measure
from .signal import Detector
from .states import Features, index_batch
from .sweep import pack
from .tokens import recognize


def group(net, dec, waves, lengths, weights):
    t = max(lengths)
    mels = mx.concatenate([engine.mel(net, x, t) for x in waves])
    taps = []
    enc = engine.encode(net, mels, 1, taps)
    prompt = net.apply_prompt(enc, "en-US")
    ids, _ = dec(prompt, [int(n) for n in lengths])
    q, s = pack(taps, lengths)
    h = (q.astype(np.float32) * s.astype(np.float32)).reshape(len(q), 2048)
    index, valid = index_batch(np.asarray(lengths))
    scores = batch_margin(weights, h[index])[valid]
    alerts = []
    for tokens, n in zip(ids, lengths, strict=True):
        early = recognize(tokens, dec.vocab, int(n), 1)["early"]
        alerts.append([[c, t - 80] for c, t in early])
    return scores, alerts


def sweep(net, dec, settings, split, bits):
    weights, rules = settings
    data = Features(split, verify=False)
    out = ROOT / f"compressed-{bits}-{split}"
    out.mkdir(exist_ok=True, parents=True)
    log = out / "inputs.json"
    cfg = dict(
        encoder=digest(DEST / f"encoder-{bits}.json"),
        detector=digest(DEST / "early-head.json"),
        order=digest(data.src / "summary.json"),
    )
    if log.exists() and json.loads(log.read_text()) != cfg:
        raise ValueError("Inconsistent compression experiment")
    write(log, cfg)
    start = time.monotonic()
    total = sum(data.frames)
    done = fresh = 0
    margins = []
    text = {}
    for j, (_, lengths, off) in enumerate(data.shards):
        path = out / f"batch-{j:04}.npz"
        events = path.with_suffix(".json")
        rows = data.rows[off : off + len(lengths)]
        if not events.exists():
            signals = []
            predictions = []
            a = 0
            while a < len(lengths):
                count = min(24, max(1, 1152 // int(lengths[min(len(lengths) - 1, a + 23)])))
                chunk = rows[a : a + count]
                x, y = group(
                    net, dec, [audio(r) for r in chunk], lengths[a : a + count].tolist(), weights
                )
                signals.append(x)
                predictions.extend(y)
                a += count
            np.savez(path, margin=np.concatenate(signals))
            write(events, dict(sha=digest(path), alerts=predictions))
            fresh += int(lengths.sum())
        rec = json.loads(events.read_text())
        if rec["sha"] != digest(path):
            raise ValueError("Malformed compression cache")
        with np.load(path, allow_pickle=False) as f:
            margins.append(f["margin"])
        for row, y in zip(rows, rec["alerts"], strict=True):
            text[row["id"]] = y
        done += int(lengths.sum())
        elapsed = time.monotonic() - start
        if j % 5 == 0 or j + 1 == len(data.shards):
            print(bits, split, off + len(rows), "/", len(data.rows), round(elapsed, 1), flush=True)
        report(
            phase=10,
            compression_test=int(split == "test"),
            bits=bits,
            done=off + len(rows),
            total=len(data.rows),
            batch=j + 1,
            batches=len(data.shards),
            elapsed=elapsed,
            eta=elapsed * (total - done) / max(1, fresh),
            chunk=80,
        )
    pred = np.concatenate(margins)
    if len(pred) != total or not np.isfinite(pred).all():
        raise ValueError("Unusable compressed detector output")
    scores = {}
    for mode, rule in rules.items():
        alerts = apply(data, pred, rule)
        if mode in USE_TEXT:
            alerts = merge(alerts, text)
        metrics = measure(data.rows, alerts)
        reserve = measure(data.rows, alerts, reserve=40, detail=False)
        write(out / f"{mode}.json", alerts)
        scores[mode] = dict(**metrics, by500_reserve=reserve["by500"])
        print(
            mode,
            metrics["hits"],
            metrics["by500"],
            reserve["by500"],
            metrics["clean_rate"],
            metrics["near_rate"],
            flush=True,
        )
    write(
        out / "summary.json",
        dict(
            bits=bits,
            weights=weight_bytes(net),
            policies=scores,
            peak_mib=mx.get_peak_memory() / 2**20,
        ),
    )
    return scores


def pick():
    baseline = json.loads((ROOT / "score-balanced-dev-reserve.json").read_text())
    choices = []
    for bits in (4, 8):
        path = ROOT / f"compressed-{bits}-dev"
        rec = json.loads((path / "summary.json").read_text())["policies"]["balanced"]
        bench = json.loads((path / "speed.json").read_text())["balanced"]
        if (
            rec["by500_reserve"] >= baseline["by500"] - 0.02 * baseline["timed_targets"]
            and rec["clean_rate"] <= 3
            and bench["rtf"] < 1
        ):
            choices.append(bits)
    selection = dict(eligible=choices, selected=min(choices, default=16))
    dest = ROOT / "compression-choice.json"
    if dest.exists() and json.loads(dest.read_text()) != selection:
        raise ValueError("Refusing to revise compression choice")
    write(dest, selection)
    print("Selected", selection, flush=True)
    return selection["selected"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("4", "8", "test"))
    args = p.parse_args()
    split = "test" if args.mode == "test" else "dev"
    bits = pick() if split == "test" else int(args.mode)
    if bits == 16:
        return
    net = load_reduced(bits)
    dec = engine.Greedy(net)
    settings = load_head()
    sweep(net, dec, settings, split, bits)
    if split == "dev":
        cache = CachedEncoder(net)
        source, warm = sample(100)
        speeds = {}
        for mode in ("balanced", "assisted"):

            def create(mode=mode):
                return Detector(net, dec, settings, mode, cache)

            entry, _ = time_stream(create, source, warm)
            speeds[mode] = entry
            print("Speed", mode, entry, flush=True)
        write(ROOT / f"compressed-{bits}-dev" / "speed.json", speeds)


if __name__ == "__main__":
    main()
