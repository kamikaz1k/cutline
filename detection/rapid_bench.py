"""Confirm single-policy alerts match the shared replay, then time individual policies."""

import argparse

import mlx.core as mx
import numpy as np

from . import nemotron as engine
from .bench import sample, time_stream
from .compress import load_reduced
from .corpus import ROOT, write
from .direct import load_head
from .fast import CachedEncoder
from .progress import report
from .rapid import Detector, MODES, settings
from .rapid_replay import AllPolicies
from .replay import LivePolicies, chunks


def verify(net, dec, cache, source):
    params = {k: settings(k) for k in MODES}
    paths = {k: Detector(net, dec, cache, params[k], k) for k in MODES}
    primary = LivePolicies(net, dec, cache, load_head())
    active = AllPolicies(primary, settings())
    expected = {k: [] for k in MODES}
    observed = {k: [] for k in MODES}
    for i, b in enumerate(chunks(source)):
        shared = active.step(b)
        for mode, detector in paths.items():
            expected[mode].extend(shared[mode])
            observed[mode].extend(detector.step(b))
            if expected[mode] != observed[mode]:
                raise ValueError(f"Different alerts at step {i} for {mode}")
    return dict(steps=i + 1, hits={k: len(v) for k, v in observed.items()})


def main():
    import wave

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits", type=int, default=16, choices=(4, 16))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    net = engine.load() if args.bits == 16 else load_reduced(args.bits)
    dec = engine.Greedy(net)
    cache = CachedEncoder(net)
    if args.verify:
        with wave.open("apple/Assets/Example.wav") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                raise ValueError("Unexpected demo format")
            data = (
                np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
            )
        check = verify(net, dec, cache, data)
        print("Shared vs single QA", check, flush=True)
        write(ROOT / f"rapid-qa-{args.bits}.json", check)
    source, warm = sample(100)
    for k in ("quick", "rapid", "rapidtext"):
        params = settings(k)

        def create(k=k, params=params):
            return Detector(net, dec, cache, params, k)

        stats, alerts = time_stream(create, source, warm)
        stats["alerts"] = len(alerts)
        stats["peak_mib"] = mx.get_peak_memory() / 2**20
        name = k if args.bits == 16 else "int4_" + k
        write(ROOT / f"live-{name}.json", stats)
        print(name, stats, flush=True)
        report(
            **{
                name + "_rtf": stats["rtf"],
                name + "_compute": stats["compute_ms"]["95"],
                name + "_over": stats["over_step"],
            }
        )


if __name__ == "__main__":
    main()
