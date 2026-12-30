"""Local 20 ms detector on a file or PCM stream. No upload, no timestamp oracle."""

import argparse
import sys
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..bird_edit import Editor
from ..nemotune.editor import HalfBlockEditor
from .artifacts import LOCK, locked
from .front import dequantize, front, quantize
from .paths import BUDGETS, ROOT, digest, write
from .predict import hidden, margins
from .stream import warm


class Model:
    hop = 20

    def __init__(self, ms, tier):
        (cfg,) = (
            c
            for c in locked()["settings"]
            if c["hop"] == 20 and c["ms"] == ms and c["tier"] == tier
        )
        self.delay = ms
        self.extension = cfg["extension"]
        self.name = cfg["name"]
        self.detector, self.net, self.params = warm(self.name, {ms: cfg}, 0.0)

    def push(self, samples, t):
        if t != self.detector.t + 20 or samples.shape != (320,):
            raise ValueError("Expected exactly one sequential 20 ms frame")
        z, alerts, _ = self.detector.push(samples)
        return alerts[self.delay], z


def check(model):
    """Substitute a different future at frame boundaries, including in steady state."""
    import mlx.core as mx

    from ..nemotron import mel

    n = 72
    lengths = (1, 2, 3, 4, 21, 67, 226, 245, 267, 286)
    rng = np.random.default_rng(25400)
    raw = rng.normal(0.0, 0.12, n * 1280).astype("f")
    waves = [raw]
    for count in lengths:
        x = raw.copy()
        x[count * 320 :] = rng.normal(0.03, 0.23, len(raw) - count * 320)
        waves.append(x)
    y = mx.concatenate([mel(model.net, v, n) for v in waves], axis=0)
    arr = np.asarray(front(model.net, y, n))
    packed = dequantize(*quantize(arr))
    fast, context = hidden(model.net, mx.array(packed))
    z = margins(model.params, fast, context)
    checks = {}
    for tag, value, step in (
        ("front", arr, 1),
        ("packed", packed, 1),
        ("fast", fast, 1),
        ("context", context, 4),
        ("scores", z, 1),
    ):
        a = np.asarray(value)
        assert a.shape[:2] == (len(waves), 4 * n // step) and np.isfinite(a).all()
        total = 0
        for j, start in enumerate(lengths, 1):
            upto = (start + step - 1) // step
            np.testing.assert_array_equal(a[j, :upto], a[0, :upto])
            if upto < len(a[0]):
                assert not np.array_equal(a[j, upto:], a[0, upto:])
            total += upto
        checks[tag] = total
    assert model.detector.t == 0
    info = {"name": model.name, "lock": digest(LOCK), "lengths": lengths, "identical": checks}
    write(ROOT / f"{model.name}-pcm-check.json", info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", help="16 kHz mono PCM16 WAV or - for raw little-endian PCM16 on stdin")
    p.add_argument("--delay-ms", type=int, choices=BUDGETS, default=250)
    p.add_argument(
        "--edit-ms",
        type=int,
        choices=(20, 10),
        default=10,
        help="Mute start grid in ms. Keeps 20 ms safety and 20 ms detector updates.",
    )
    p.add_argument("--tier", choices=("primary", "strict", "matched"), default="primary")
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
            result = check(model)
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
