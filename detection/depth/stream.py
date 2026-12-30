"""One live causal state per utterance. Accept exactly 20 ms of new audio per step."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..cadence.realtime import DSP as OriginalDSP
from ..cadence.realtime import Detector, batch_events
from ..cadence.score import queued
from ..cadence.stream import samples
from ..fast import CachedEncoder
from ..recovery.continuous import audio
from ..recovery.live import distribution
from . import LAYOUT
from .common import ROOT, read, sha, write
from .package import load_file
from .predict import hidden, margins, standalone


class PathEncoder(CachedEncoder):
    """Reuse the original incremental kernel, with each student's layer and tap counts."""

    def __init__(self, net, depth, taps):
        enc = net.encoder
        self.layers = enc.layers[:depth]
        self.intermediate_layers = tuple(taps)
        assert self.intermediate_layers == tuple(sorted(set(taps)))
        assert 1 <= min(taps) <= max(taps) <= depth <= len(enc.layers)
        assert enc.args.conv_kernel_size == 9
        pos = enc.pos_enc.pos_emb_for(57, mx.float16)[:, :57]
        self.pos = [
            layer.self_attn.linear_pos(pos).reshape(1, 57, 8, 128).transpose(0, 2, 1, 3)
            for layer in self.layers
        ]
        self.masks = [
            mx.where(mx.arange(57) < 56 - i, -mx.inf, 0).astype(mx.float16)[
                None, None, None
            ]
            for i in range(57)
        ]
        mx.eval(self.pos, self.masks)
        self.call = mx.compile(self._call)


class DSP(OriginalDSP):
    def __init__(self, net):
        self.net = net
        depth = len(net.encoder.layers)
        fast, taps = LAYOUT[depth]
        assert taps[-1] == depth
        self.full = PathEncoder(net, depth, (fast, *taps[:-1]))
        self.partial = PathEncoder(net, fast, (fast,))
        self.project = mx.compile(self._project)


def detector(file, rules):
    net, params = load_file(file)
    dsp = DSP(net)
    weights = {k: np.asarray(v) for k, v in params.items()}
    return dsp, weights, rules


def warm(setup):
    runner = Detector(*setup)
    for _ in range(72):
        runner.push(np.zeros(320, "f"))


def parity(net, params, z, prefix):
    if len(net.encoder.layers) == 24:
        from ..cadence.stream import parity as original_parity

        return original_parity(
            net, {k: mx.array(v) for k, v in params.items()}, z, prefix
        )
    fast = np.stack([r[0] for r in prefix])
    slow = np.stack([r[1] for r in prefix[::4]])
    x = mx.array(np.stack([r[2] for r in prefix])[None])
    weights = {k: mx.array(v) for k, v in params.items()}
    expected = np.asarray(margins(weights, mx.array(fast[None]), mx.array(slow[None])))[
        0
    ]
    err = float(np.max(np.abs(z[: len(prefix)] - expected)))
    af, ac = hidden(net, x)

    def diff(a, b):
        a = np.asarray(a[0]).astype("f")
        return float(np.linalg.norm(a - b) / np.linalg.norm(a))

    diffs = {
        "headMax": err,
        "fastRelative": diff(af, fast),
        "slowRelative": diff(ac, slow),
    }
    assert err < 0.001 and max(diffs.values()) < 0.025, diffs
    return diffs


def capture(setup, blocks, rest=0.0, check=256):
    assert check % 4 == 0 and check <= len(blocks)
    dsp, weights, rules = setup
    live = Detector(*setup)
    z = np.empty((len(blocks), 15, 5), "f")
    service = np.empty(len(blocks), np.int64)
    prefix = []
    events = {ms: [] for ms in rules}
    for j, block in enumerate(blocks):
        tic = time.perf_counter_ns()
        score, hits, evidence = live.push(block, debug=j < check)
        service[j] = time.perf_counter_ns() - tic
        z[j] = score
        if j < check:
            prefix.append(evidence)
        for ms, h in hits.items():
            if h:
                events[ms].append(h)
        if rest and (j + 1) % 16 == 0:
            time.sleep(rest)
    assert np.isfinite(z).all()
    for ms, rule in rules.items():
        assert events[ms] == batch_events(z, rule)
    qa = parity(dsp.net, weights, z, prefix) if check else {}
    ms = service / 1e6
    waits = queued(ms, [len(blocks)])
    stats = {
        "throughput": float(20 / ms.mean()),
        "step": distribution(ms),
        "full": distribution(ms[::4]),
        "partial": distribution(ms[np.arange(len(ms)) % 4 > 0]),
        "wait": distribution(waits),
        "slow": int((ms > 20).sum()),
        "peak": int(mx.get_peak_memory()),
        "prefix": qa,
    }
    return z, events, service, stats


def primary(tag, bits=4):
    from .evaluate import locked

    doc = locked(bits)
    return {
        c["ms"]: c
        for c in doc["settings"]
        if c["name"] == tag and c["tier"] == "primary"
    }


def bench(tag, rest, source="mix", bits=4):
    from .evaluate import lockfile

    file = standalone(tag, bits)
    rule = primary(tag.removesuffix("-half"), bits)
    assert len(rule) == 3
    ref, pcm = audio(source)
    dest = ROOT / f"w{bits}" / "stream"
    dest.mkdir(exist_ok=True, parents=True)
    output = dest / f"{tag}-{source}.npz"
    stamp = {
        "audio": ref["pcmSha256"],
        "model": sha(file),
        "selection": sha(lockfile(bits)),
        "code": sha(Path(__file__)),
    }
    stamp_file = output.with_suffix(".json")
    if stamp_file.exists():
        result = read(stamp_file)
        assert result["stamp"] == stamp and sha(output) == result["trace"]
        return result
    setup = detector(file, rule)
    warm(setup)
    z, hits, service, stats = capture(setup, samples(pcm), rest=rest)
    np.savez(output, z=z, service=service)
    result = {"stamp": stamp, "trace": sha(output), "stats": stats, "hits": hits}
    write(stamp_file, result)
    print(tag, source, stats, flush=True)
    return result


def teacher(rest, source="mix"):
    """Recheck the full 20 ms teacher under the exact same local load."""
    from ..cadence.artifacts import LOCK, locked, weights
    from ..cadence.predict import load
    from ..cadence.stream import DEST

    rule = {
        c["ms"]: c
        for c in locked()["settings"]
        if c["hop"] == 20 and c["tier"] == "primary"
    }
    assert len(rule) == 3 and all(c["name"] == "step8" for c in rule.values())
    ref, pcm = audio(source)
    out = ROOT / "w4" / "stream" / f"teacher-{source}.npz"
    out.parent.mkdir(exist_ok=True, parents=True)
    saved = out.with_suffix(".json")
    stamp = {
        "audio": ref["pcmSha256"],
        "model": weights("step8")[1],
        "selection": sha(LOCK),
        "code": sha(Path(__file__)),
    }
    if saved.is_file():
        record = read(saved)
        assert record["stamp"] == stamp and record["trace"] == sha(out)
        return record
    net, params = load("step8")
    setup = (OriginalDSP(net), {k: np.asarray(v) for k, v in params.items()}, rule)
    warm(setup)
    z, hits, service, stats = capture(setup, samples(pcm), rest=rest)
    prior = read(DEST / f"{source}-step8.json")
    assert prior["stamp"]["pcm"] == stamp["audio"]
    same = {str(k): v == prior["events"][str(k)] for k, v in hits.items()}
    np.savez(out, z=z, service=service)
    record = {
        "stamp": stamp,
        "trace": sha(out),
        "hits": hits,
        "stats": stats,
        "matchesPrior": same,
    }
    write(saved, record)
    print("Teacher", source, stats, "alert agreement", same, flush=True)
    return record


def smoke():
    file = ROOT / "preflight/mechanics-half.safetensors"
    cfg = read(ROOT / "preflight/prior-dev.json")["rows"][0]
    setup = detector(file, {100: cfg})
    warm(setup)
    # Synthetic audio only. The model is for mechanics, never a candidate.
    x = np.random.default_rng(3289).normal(0, 0.05, size=(272, 320)).astype("f")
    z, _, _, stats = capture(setup, x)
    x[137:] = 0.0
    other, *_ = capture(setup, x, check=0)
    np.testing.assert_array_equal(z[:137], other[:137])
    assert not np.array_equal(z[137:], other[137:])
    print("Mechanics check", stats["prefix"], "137 prefix scores unchanged")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--source", choices=("mix", "test"), default="mix")
    p.add_argument("--rest", type=float, default=0.012)
    args = p.parse_args()
    for item in args.tags:
        if item == "smoke":
            smoke()
        elif item == "teacher":
            teacher(args.rest, args.source)
        else:
            bench(item, args.rest, args.source)
