"""Bounded local inference on Apple silicon. No transcripts, file boundaries or reference times."""

import time
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from .bird_encoder import FEATURES, empty, encode, load_weights, quantize, steady_masks
from .bird_io import WEIGHTS, digest, read
from .bird_policy import LiveGate


def head_step(p, x, history, depth, hop=80):
    """A sequence of cache entries per dilation, updated on every input tick."""

    def linear(name, z):
        return mx.addmm(p[name + ".bias"], z, p[name + ".weight"].T)

    def norm(name, z):
        return mx.fast.layer_norm(z, p[name + ".weight"], p[name + ".bias"], 1e-5)

    y = mx.clip((x.reshape(1, FEATURES).astype(mx.float32) - p["mean"]) * p["scale"], -6, 6)
    y = nn.gelu(linear("project", y))
    new = []
    for j in range(depth):
        key = f"blocks.{j}."
        u = norm(key + "norm", y)
        h = history[j]
        d = h.shape[0] // 2
        mixed = mx.concatenate([h[:1], h[d : d + 1], u], axis=-1)
        new.append(mx.concatenate([h[1:], u], axis=0))
        y = y + linear(key + "finish", nn.gelu(linear(key + "mix", mixed)))
    logits = linear("out", norm("norm", y)).reshape(-1, 6)
    return logits[:, 1:] - logits[:, :1], new


def load_head(path):
    with np.load(path, allow_pickle=False) as archive:
        head = {k: mx.array(v.astype("f")) for k, v in archive.items()}
    mx.eval(head)
    return head


class Stream:
    def __init__(self, weights, head, rule, hop=80, reuse=False):
        self.weights = weights
        self.head = head
        self.rule = rule
        self.hop = hop
        self.depth = sum(k.endswith(".mix.weight") for k in head)
        self.width = head["norm.weight"].size
        self.zero_encoder = empty()
        self.zero_head = [
            mx.zeros((2 * (2**i) * (80 // hop), self.width)) for i in range(self.depth)
        ]
        self.ticks = [mx.array([i]) for i in range(161)]
        mx.eval(self.zero_encoder, self.zero_head, self.ticks)
        self.call = mx.compile(self._step)
        self.reuse = reuse
        self.steady_after, self.masks = steady_masks(hop // 20)
        self.steady = mx.compile(self._steady)
        self.reset()

    def reset(self):
        self.gate = LiveGate(self.rule)
        self.enc, self.h = self.zero_encoder, self.zero_head
        self.index = 0

    def _step(self, x, state, h, tick):
        taps, state = encode(self.weights, x, state, tick)
        margin, h = head_step(self.head, quantize(taps), h, self.depth, self.hop)
        return margin, state, h

    def _steady(self, x, state, h):
        taps, state = encode(self.weights, x, state, masks=self.masks)
        margin, h = head_step(self.head, quantize(taps), h, self.depth, self.hop)
        return margin, state, h

    def push(self, x, tick):
        assert len(x) == self.hop * 16 and x.dtype == np.float32
        data = mx.array(x).reshape(1, 1, -1)
        if self.reuse and self.index >= self.steady_after:
            y, self.enc, self.h = self.steady(data, self.enc, self.h)
        else:
            y, self.enc, self.h = self.call(
                data, self.enc, self.h, self.ticks[min(self.index, 160)]
            )
        mx.eval(y, self.enc, self.h)
        self.index += 1
        scores = np.asarray(y)
        return self.gate.push(scores, tick), scores

    def warm(self):
        for i in range(36):
            self.push(np.zeros(self.hop * 16, dtype="f"), i * self.hop + 20)
        self.reset()


def load_detector(path, profile=None):
    config = read(path)
    weights = path.parent / config["head"]
    if digest(weights) != config["sha256"]:
        raise ValueError("Detector changed")
    if "encoder_file" in config:
        from .bird_package import restore_encoder

        encoder = restore_encoder(path.parent, config)
    else:
        encoder = load_weights()
    return Stream(
        encoder,
        load_head(weights),
        config["profiles"][profile]["rule"] if profile else config["rule"],
        config.get("hop", 80),
        config.get("reuse_mask", False),
    )


def blocks(pcm, n, hop=80, phase=20):
    assert 0 < phase <= hop
    offset = 16 * (hop - phase)
    out = np.zeros(n * 16 * hop, np.float32)
    out[offset : offset + len(pcm)] = pcm
    return out.reshape(n, hop * 16)


def main(default_preset=WEIGHTS / "detector.json"):
    import argparse
    import sys
    from contextlib import ExitStack

    from .bird_edit import Editor

    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="16 kHz mono 16-bit WAV or - for raw PCM on stdin")
    parser.add_argument("--preset", type=Path, default=default_preset)
    parser.add_argument(
        "--step-ms", type=int, choices=(20, 40, 80), help="Time between acoustic decisions"
    )
    parser.add_argument("--output", type=Path, help="Write a censored WAV to a new file")
    parser.add_argument(
        "--delay-ms",
        type=int,
        choices=(100, 250, 500),
        help="Playback delay for editing, default 250 or the profile delay",
    )
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Allow the active-word signal to extend an existing mute",
    )
    parser.add_argument(
        "--profile", help="Use an optional locked profile, e.g. delay100_f20 or guarded"
    )
    args = parser.parse_args()
    mx.set_cache_limit(96 * 2**20)
    if args.step_ms and args.step_ms != 80:
        path = args.preset.parent / f"clock-{args.step_ms}.json"
        if not path.is_file() or read(path)["primary"] != digest(args.preset):
            parser.error("No matching threshold file for the selected clock")
        args.preset = path
    cfg = read(args.preset)
    if args.profile and args.profile not in cfg.get("profiles", {}):
        parser.error("Unknown profile for this checkpoint")
    if args.step_ms and args.step_ms != cfg["hop"]:
        parser.error("The chosen preset uses a different update interval")
    if (args.extend or args.delay_ms) and not args.output:
        parser.error("Specify --output for playback edits")
    setting = cfg["profiles"][args.profile] if args.profile else cfg
    delay = args.delay_ms or setting.get("delay", 250)
    if args.delay_ms and args.delay_ms != setting.get("delay", args.delay_ms):
        parser.error("Choose a playback delay consistent with the named profile")
    detector = load_detector(args.preset, args.profile)
    detector.warm()
    with ExitStack() as stack:
        if args.audio == "-":

            def source(n):
                return sys.stdin.buffer.read(n * 2)
        else:
            f = stack.enter_context(wave.open(args.audio, "rb"))
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                raise ValueError("Expected mono PCM16 WAV at 16 kHz")
            source = f.readframes
        editor = None
        if args.output:
            dest = stack.enter_context(args.output.open("xb"))
            stream = stack.enter_context(wave.open(dest, "wb"))
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            editor = Editor(
                stream.writeframesraw, delay, setting["extension"] if args.extend else 240
            )
        read_stream(detector, source, editor)


def read_stream(detector, read_pcm, editor=None):
    import json

    from matchbox.vocabulary import CLASSES

    hop = detector.hop
    total = 0
    end = None
    first = True
    t = 20
    while end is None or t <= end + 800:
        size = 320 if first else hop * 16
        raw = read_pcm(size) if end is None else b""
        total += len(raw) // 2
        samples = np.zeros(hop * 16, np.float32)
        if len(raw) < size * 2 and end is None:
            end = total / 16
        start = len(samples) - size
        samples[start : start + len(raw) // 2] = np.frombuffer(raw, dtype="<i2") / 32768
        before = time.perf_counter_ns()
        alert, scores = detector.push(samples, t)
        ns = time.perf_counter_ns() - before
        duration = ns / 1e6
        if editor:
            editor.push(raw, t, alert, scores, ns)
        if alert:
            print(
                json.dumps(
                    {"label": CLASSES[alert[0]], "input_ms": t, "step_ms": round(duration, 3)}
                ),
                flush=True,
            )
        first = False
        t += hop
    if editor:
        editor.finish()


if __name__ == "__main__":
    main()
