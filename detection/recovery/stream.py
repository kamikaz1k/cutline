"""Run the development-selected verifier with Earlybird on one incoming PCM stream."""

import argparse
import sys
import time
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..bird_io import digest, read
from .common import BUDGETS, OUT, PRIMARY, WEIGHTS

CONFIG = WEIGHTS / "detector.json"
TIERS = ("matched", "guarded", "adaptive_limit", "preserve")
ALTERNATIVES = ("direct", "wait")
EXTRA_CONFIG = WEIGHTS / "alternatives.json"


def export(alternatives=False):
    """Save just the playback profiles and weights. No test data or feature caches."""
    from ..earlybird_corpus import write
    from .calibrate import LOCK, locked
    from .predict import weights

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    profiles = {}
    hashes = {}
    for row in locked()["settings"]:
        if alternatives:
            if row["kind"] not in ALTERNATIVES or row["tier"] != "adaptive_limit":
                continue
            profile = row["kind"]
        elif row["kind"] == "verifier":
            profile = row["tier"]
        else:
            continue
        cfg = {k: v for k, v in row.items() if k != "dev"}
        profiles.setdefault(profile, {})[str(cfg["ms"])] = cfg
        src = weights(cfg["net"])
        dst = WEIGHTS / src.name
        if not dst.exists():
            with dst.open("xb") as out:
                out.write(src.read_bytes())
        if digest(src) != digest(dst):
            raise RuntimeError("Existing verifier differs from the frozen run")
        hashes[src.name] = digest(dst)
    output = EXTRA_CONFIG if alternatives else CONFIG
    assert set(profiles) == set(ALTERNATIVES if alternatives else TIERS) and all(
        set(g) == set(map(str, BUDGETS)) for g in profiles.values()
    )
    manifest = {
        "primary": digest(PRIMARY),
        "selection": digest(LOCK),
        "profiles": profiles,
        "weights": hashes,
    }
    if output.exists() and read(output) != manifest:
        raise ValueError("A different release is already present")
    write(output, manifest)
    print("Saved", len(hashes), "classifier heads for", len(profiles) * len(BUDGETS), "profiles")


def setting(ms, tier):
    release = read(EXTRA_CONFIG if tier in ALTERNATIVES else CONFIG)
    if release["primary"] != digest(PRIMARY):
        raise ValueError("Primary checkpoint differs from the verifier's reference")
    cfg = release["profiles"][tier][str(ms)]
    path = WEIGHTS / (cfg["net"] + ".npz")
    if (
        path.parent != WEIGHTS
        or digest(path) != release["weights"][path.name]
        or cfg["ms"] != ms
        or (cfg["kind"], cfg["tier"])
        != ((tier, "adaptive_limit") if tier in ALTERNATIVES else ("verifier", tier))
    ):
        raise ValueError("Mismatched profile")
    return cfg, path


class Stream:
    hop = 80

    def __init__(self, ms=250, tier="matched"):
        import mlx.core as mx

        from ..bird_encoder import encode, quantize
        from ..bird_live import head_step, load_detector

        mx.set_cache_limit(96 * 2**20)
        m = self.model = load_detector(PRIMARY)
        if not m.reuse or m.hop != self.hop:
            raise ValueError("Expected the 80 ms Earlybird profile")

        def step(raw, enc, h, tick=None):
            z, enc = (
                encode(m.weights, raw, enc, tick)
                if tick is not None
                else encode(m.weights, raw, enc, masks=m.masks)
            )
            x = quantize(z)
            y, h = head_step(m.head, x, h, m.depth, m.hop)
            return x.reshape(-1), y, enc, h

        self.initial = mx.compile(lambda raw, enc, h, tick: step(raw, enc, h, tick))
        self.steady = mx.compile(lambda raw, enc, h: step(raw, enc, h))
        self.mx = mx
        self.reset(ms, tier)

    def reset(self, ms, tier):
        from .grading import adaptive
        from .live import Recovery

        self.verifier = Recovery(*setting(ms, tier))
        self.extension = adaptive(ms)["extension"]
        self.enc, self.h = self.model.zero_encoder, self.model.zero_head
        self.j = 0

    def push(self, audio, tick):
        j, m, mx = self.j, self.model, self.mx
        if audio.dtype != np.float32 or audio.shape != (1280,) or tick != 20 + j * 80:
            raise ValueError("Expected one 80 ms block ending at the next clock tick")
        raw = mx.array(audio).reshape(1, 1, -1)
        if j < m.steady_after:
            x, y, self.enc, self.h = self.initial(raw, self.enc, self.h, m.ticks[min(j, 160)])
        else:
            x, y, self.enc, self.h = self.steady(raw, self.enc, self.h)
        mx.eval(x, y, self.enc, self.h)
        self.j += 1
        scores = np.asarray(y)
        event, _, _ = self.verifier.push(audio, np.asarray(x), scores, tick)
        return event, scores

    def warm(self):
        for i in range(self.model.steady_after + 2):
            self.push(np.zeros(1280, "f"), 20 + i * 80)
        self.enc, self.h = self.model.zero_encoder, self.model.zero_head
        self.j = 0
        self.verifier.reset()


def check():
    """Compare a live push per block with the independent saved-feature replay."""
    from types import SimpleNamespace

    from ..bird_edit import Editor
    from ..bird_live import blocks
    from ..earlybird_corpus import write
    from .continuous import DEST, audio
    from .decision import apply
    from .live import distribution
    from .native import Stream as Head

    ref, pcm = audio("mix")
    receipt = read(DEST / "mix.json")
    assert receipt["pcm"] == ref["pcmSha256"] and digest(DEST / "mix.npz") == receipt["sha"]
    with np.load(DEST / "mix.npz", allow_pickle=False) as data:
        x, m, sound = data["x"], data["m"], data["sound"]
    batch = SimpleNamespace(m=m, off=np.array([0]), owners=np.zeros(len(m), np.int32))
    frames = blocks(pcm.astype("f") / 32768, len(m))
    model = Stream()
    model.warm()
    report = {"config": digest(CONFIG), "pcm": receipt["pcm"], "ticks": len(m), "profiles": {}}
    for ms in BUDGETS:
        cfg, path = setting(ms, "matched")
        y, _ = Head.load(path).push(m, x, sound)
        events = apply(batch, y, cfg).get(0, [])
        model.reset(ms, "matched")
        elapsed, actual = [], []
        emitted = bytearray()
        editor = Editor(emitted.extend, ms, model.extension)
        pos = 0
        error = 0.0
        for j, block in enumerate(frames):
            tick = 20 + 80 * j
            before = time.perf_counter_ns()
            event, scores = model.push(block, tick)
            delta = time.perf_counter_ns() - before
            elapsed.append(delta / 1e6)
            error = max(error, float(np.max(np.abs(scores - m[j]))))
            if event:
                actual.append(event)
            raw = pcm[pos : tick * 16].tobytes()
            pos = tick * 16
            editor.push(raw, tick, event, scores, delta)
        editor.finish()
        assert error < 1e-4 and actual == events and len(emitted) == len(pcm) * 2
        out = np.frombuffer(emitted, dtype="<i2")
        assert np.all((out == 0) | (out == pcm)) and np.any(out != pcm) and np.any(out != 0)
        profile = {
            "alerts": len(actual),
            "step": distribution(elapsed),
            "maxError": error,
            "peakBufferMS": editor.peak_bytes / 32,
            "slow": int(np.sum(np.array(elapsed) > 80)),
        }
        report["profiles"][str(ms)] = profile
        print(ms, "ms", profile, flush=True)
    write(OUT / "stream-test.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "audio", nargs="?", help="16 kHz mono PCM16 WAV, or - for raw little-endian PCM on stdin"
    )
    p.add_argument("--delay-ms", type=int, choices=BUDGETS, default=250)
    p.add_argument("--tier", choices=TIERS + ALTERNATIVES, default="matched")
    p.add_argument("--output", type=Path, help="Write edited audio to a new WAV")
    p.add_argument("--export", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.audio and (not (args.export or args.check) or args.output):
        p.error("Provide an input file or use --export or --check")
    if args.export:
        export()
        export(True)
    if args.check:
        check()
    if not args.audio:
        return
    from ..bird_edit import Editor
    from ..bird_live import read_stream

    with ExitStack() as stack:
        if args.audio == "-":

            def source(n):
                return sys.stdin.buffer.read(n * 2)
        else:
            f = stack.enter_context(wave.open(args.audio, "rb"))
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                p.error("Expected mono PCM16 WAV at 16 kHz")
            source = f.readframes
        detector = Stream(args.delay_ms, args.tier)
        detector.warm()
        editor = None
        if args.output:
            file = stack.enter_context(args.output.open("xb"))
            dest = stack.enter_context(wave.open(file, "wb"))
            dest.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            editor = Editor(dest.writeframesraw, args.delay_ms, detector.extension)
        read_stream(detector, source, editor)


if __name__ == "__main__":
    main()
