"""Run tuned Nemotron on an arbitrary local mono PCM16 WAV or stdin. No uploads."""

import argparse
import sys
import wave
from contextlib import ExitStack
from pathlib import Path

from ..bird_edit import Editor
from .artifacts import locked
from .editor import HalfBlockEditor
from .shared import BUDGETS
from .stream import warmed


class Model:
    """Adapter for the existing bounded PCM reader and editor."""

    hop = 80

    def __init__(self, ms, tier):
        (cfg,) = (
            s
            for s in locked()["settings"]
            if s["tier"] == tier and s["ms"] == ms and s["name"].startswith("tuned")
        )
        self.delay = ms
        self.extension = cfg["extension"]
        self.detector, _ = warmed(cfg["name"], {ms: cfg})

    def push(self, samples, t):
        if samples.shape != (1280,) or self.detector.clock != t:
            raise ValueError("Unexpected frame length or timestamp")
        # The shared PCM reader left-pads its first 20 ms to a full frame.
        score, events, _ = self.detector.push(samples[-320:] if t == 20 else samples)
        return events[self.delay], score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", help="16 kHz mono PCM16 WAV or - for raw little-endian PCM16 on stdin")
    p.add_argument("--delay-ms", type=int, choices=BUDGETS, default=250)
    p.add_argument(
        "--edit-ms",
        type=int,
        choices=(20, 10),
        default=20,
        help="Mute start grid in ms. Keeps 20 ms safety and 80 ms detector updates.",
    )
    p.add_argument(
        "--tier", choices=("primary", "strict", "matched", "adaptive"), default="primary"
    )
    p.add_argument("--output", type=Path, help="Optional new WAV file for censored speech")
    p.add_argument(
        "--check-prefix",
        action="store_true",
        help="Verify future PCM cannot change earlier scores on synthetic input",
    )
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Output already exists")
    with ExitStack() as stack:
        if args.audio == "-":

            def read_pcm(n):
                return sys.stdin.buffer.read(n * 2)
        else:
            f = stack.enter_context(wave.open(args.audio, "rb"))
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                p.error("Expected a 16 kHz mono PCM16 WAV")
            read_pcm = f.readframes
        from ..bird_live import read_stream

        model = Model(args.delay_ms, args.tier)
        if args.check_prefix:
            from .prefix import check

            result = check(model, args.tier)
            print("Passed PCM suffix checks", result["identical"], file=sys.stderr, flush=True)
        editor = None
        if args.output:
            stream = stack.enter_context(args.output.open("xb"))
            out = stack.enter_context(wave.open(stream, "wb"))
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            editor_type = HalfBlockEditor if args.edit_ms == 10 else Editor
            editor = editor_type(out.writeframesraw, args.delay_ms, model.extension)
        read_stream(model, read_pcm, editor)


if __name__ == "__main__":
    main()
