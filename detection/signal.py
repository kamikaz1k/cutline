"""Emit live word alerts from 16 kHz mono PCM, with no full transcript stored."""

import argparse
import json
import sys
import time
import wave

import numpy as np
from matchbox.vocabulary import CLASSES
from .direct import Signals, load_head, quantize, USE_TEXT
from .tokens import steps


class Detector:
    def __init__(self, net, decoder, settings, mode, fast=None):
        from .live import Stream

        with_text = mode in USE_TEXT or mode == "stagedtext"
        if with_text and decoder is None:
            raise ValueError("Joint detection needs the streaming decoder")
        self.stream = Stream(net, decoder if with_text else None, 1, fast)
        if mode in ("staged", "stagedtext"):
            from .staged import StagedSignals, load_rule

            self.pipe = StagedSignals(settings, mode, load_rule())
        else:
            self.pipe = Signals(settings, mode)

    def step(self, block):
        features = []
        self.stream.step(block, taps=features)
        states = quantize(np.stack([np.asarray(x)[0, 0] for x in features]))
        tracker = self.stream.tracker
        alerts = self.pipe.push(states, tracker.early)
        tracker.early.clear()
        tracker.closed.clear()
        return alerts


def pcm(read, *, flush=True):
    """Read exactly the samples that have arrived. Charge padding to the clock at EOF."""
    n = 320
    frames = 0
    samples = 0
    while True:
        buf = read(n)
        if len(buf) % 2 or len(buf) > 2 * n:
            raise ValueError("Bad signed 16-bit PCM length")
        x = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768
        samples += len(x)
        if len(x) < n:
            if flush and samples:
                while frames < steps(samples):
                    yield np.pad(x, (0, n - len(x)))
                    frames += 1
                    n = 1280
                    x = np.empty(0, np.float32)
            break
        yield x
        frames += 1
        n = 1280


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", help="16 kHz mono s16 WAV")
    src.add_argument("--stdin", action="store_true", help="headerless 16 kHz mono s16le stream")
    p.add_argument(
        "--mode",
        choices=[
            "head",
            "strict",
            "combo",
            "balanced",
            "assisted",
            "blend",
            "blendtext",
            "staged",
            "stagedtext",
            "compact",
            "student",
            "labels",
            "studentstrict",
            "labelsstrict",
        ],
        default="head",
    )
    p.add_argument("--reference", action="store_true", help="Use unoptimized streaming attention")
    p.add_argument(
        "--bits", type=int, choices=[4, 8, 16], help="Encoder precision (teacher 16, compact 4)"
    )
    p.add_argument("--no-flush", action="store_true", help="stop at last complete block")
    args = p.parse_args()
    if args.mode.startswith(("student", "labels")):
        if args.bits not in (None, 16) or args.reference:
            p.error("The small CPU models have fixed precision and no attention")
        from .tiny import SmallDetector, load_tiny

        params = load_tiny(args.mode)

        def create():
            return SmallDetector(params)
    elif args.mode == "compact":
        if args.bits not in (None, 4):
            p.error("The compact encoder uses 4-bit weights")
        from .compact import load_encoder, load_settings, factory

        create = factory(load_encoder(), load_settings(), args.reference)
    else:
        from . import nemotron as engine
        from .fast import CachedEncoder

        if args.bits in (None, 16):
            net = engine.load()
        else:
            from .compress import load_reduced

            net = load_reduced(args.bits)
        text = args.mode in USE_TEXT or args.mode == "stagedtext"
        decoder = engine.Greedy(net) if text else None
        params = load_head()
        cache = None if args.reference else CachedEncoder(net)

        def create():
            return Detector(net, decoder, params, args.mode, cache)

    warm = create()
    warm.step(np.zeros(320, np.float32))
    warm.step(np.zeros(1280, np.float32))
    del warm
    model = create()

    def run(read):
        for buf in pcm(read, flush=not args.no_flush):
            start = time.perf_counter()
            events = model.step(buf)
            cost = round((time.perf_counter() - start) * 1000, 3)
            for cls, now in events:
                print(json.dumps(dict(label=CLASSES[cls], input_ms=now, step_ms=cost)), flush=True)

    if args.wav:
        with wave.open(args.wav, "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected 16 kHz mono 16-bit PCM")
            run(w.readframes)
    else:
        run(lambda n: sys.stdin.buffer.read(n * 2))


if __name__ == "__main__":
    main()
