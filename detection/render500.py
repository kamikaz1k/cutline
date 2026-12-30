"""Apply a 500 ms delayed edit to a local 16 kHz mono WAV using only causal decisions."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
from time import perf_counter
import wave

import numpy as np

from .mask500 import crops, load_window
from .signal import Detector

RATE = 16000
BLOCK = 320


class Delay:
    """Virtual 20 ms callbacks over a 25-block PCM ring and a small decision queue."""

    def __init__(self, window, tone=True):
        self.window = window
        self.tone = tone
        self.queue = deque()
        self.future = deque()
        self.input_ms = 0
        self.written = 0
        self.stop = self.opened = -1
        self.last_ready = -1
        self.intervals = []

    def submit(self, tick, wait):
        if tick != self.input_ms or tick < 20 or (tick - 20) % 80:
            raise ValueError("An alert must arrive on its causal input step")
        ready = math.ceil((tick + wait + self.window.guard) / 20) * 20
        if ready < self.last_ready:
            raise ValueError("Out-of-order compute")
        self.last_ready = ready
        span = self.window.interval(tick, wait, (tick + self.window.forward) * 16)
        if span is not None:
            self.future.append((ready, *span))

    def push(self, block, wait=0, count=0):
        if block.dtype != np.int16 or len(block) != BLOCK or block.ndim != 1:
            raise ValueError("Expected one 20 ms signed mono block")
        self.input_ms += 20
        for _ in range(count):
            self.submit(self.input_ms, wait)
        self.queue.append(block)
        if self.input_ms < self.window.playback:
            return None
        buf = self.queue.popleft()
        start = self.written
        end = start + BLOCK
        while self.future and self.future[0][0] <= self.input_ms:
            _, a, b = self.future.popleft()
            if a < start:
                raise ValueError("Attempted to change samples already sent")
            # With this gate's full backwards reach, the first safe slot
            # starts exactly when each decision becomes editable.
            if a > start:
                raise ValueError("The renderer expects the frozen 500 ms window")
            if a > self.stop or not self.intervals:
                self.opened = a
                self.intervals.append([a, b])
            self.stop = max(b, self.stop)
            self.intervals[-1][1] = self.stop
        self.written = end
        if start >= self.stop:
            return buf
        if not self.tone:
            return np.zeros_like(buf)
        # A quiet sine replaces the word. No original samples pass during a cut.
        k = np.arange(start, end)
        amp = np.clip(np.minimum(k - self.opened, self.stop - k - 1) / 80, 0, 1)
        return np.rint(1800 * amp * np.sin(2 * np.pi * 800 * (k - self.opened) / RATE)).astype(
            np.int16
        )


def render(read, emit, detector, window, tone=True, timer=perf_counter):
    ring = Delay(window, tone)
    length = sent = 0
    incoming = []
    alerts = []
    timing = {}
    service = []
    backlog = 0.0
    done = False
    while not done or sent < length:
        block = np.empty(0, dtype=np.int16) if done else read()
        if len(block) > BLOCK:
            raise ValueError("Input block too long")
        length += len(block)
        if len(block) < BLOCK:
            done = True
            if length == sent:
                break
            block = np.pad(block, (0, BLOCK - len(block)))
        incoming.append(block)
        now = ring.input_ms + 20
        events = []
        if (now - 20) % 80 == 0:
            begin = timer()
            x = np.concatenate(incoming).astype(np.float32) / 32768
            incoming.clear()
            events = detector.step(x)
            elapsed = (timer() - begin) * 1000
            service.append(elapsed)
            backlog = max(0.0, backlog - 80) + elapsed
            for c, t in events:
                if t != now:
                    raise ValueError("Unaligned event")
                alerts.append([c, t])
                timing[t] = backlog
        out = ring.push(block, backlog, len(events))
        if out is not None:
            payload = out[: min(BLOCK, length - sent)]
            emit(payload)
            sent += len(payload)
    intervals = [(a, min(b, length)) for a, b in ring.intervals if a < length]
    if sent != length or intervals != crops(window, alerts, timing, length):
        raise ValueError("Bounded output differs from independent timing replay")
    return dict(
        samples=sent,
        events=alerts,
        compute_ms=service,
        wait_ms=timing,
        cuts=intervals,
        edit_samples=sum(b - a for a, b in intervals),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--bits", choices=[4, 16], type=int, default=4)
    p.add_argument(
        "--mode",
        choices=["staged", "stagedtext", "blend", "balanced", "strict", "head"],
        default="staged",
    )
    p.add_argument("--silence", action="store_true")
    args = p.parse_args()
    record = args.output.with_suffix(".json")
    if args.output.suffix.lower() != ".wav" or args.output.exists() or record.exists():
        p.error("Use a new output WAV name with no existing JSON sidecar")
    start = perf_counter()
    from . import nemotron as engine
    from .compress import load_reduced
    from .direct import load_head
    from .fast import CachedEncoder

    window = load_window()
    if window.backward != 500:
        raise ValueError("Expecting the retained 500 ms calibration")
    with wave.open(str(args.wav)) as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (RATE, 1, 2):
            p.error("Use 16 kHz mono 16-bit PCM WAV")
        net = engine.load() if args.bits == 16 else load_reduced(args.bits)
        dec = engine.Greedy(net) if args.mode == "stagedtext" else None
        settings = load_head()
        cache = CachedEncoder(net)

        def create():
            return Detector(net, dec, settings, args.mode, cache)

        init_ms = (perf_counter() - start) * 1000
        warm_begin = perf_counter()
        warm = create()
        for n in (320, 1280, 1280):
            warm.step(np.zeros(n, np.float32))
        del warm
        warm_ms = (perf_counter() - warm_begin) * 1000

        def read():
            return np.frombuffer(src.readframes(BLOCK), dtype="<i2")

        began = perf_counter()
        with args.output.open("xb") as f, wave.open(f, "wb") as dst:
            dst.setparams(src.getparams())
            rec = render(
                read,
                lambda x: dst.writeframesraw(x.astype("<i2").tobytes()),
                create(),
                window,
                not args.silence,
            )
        if rec["samples"] != src.getnframes():
            raise ValueError("Unexpected input length")
        rec.update(
            bits=args.bits,
            mode=args.mode,
            playback_ms=window.playback,
            silence=args.silence,
            init_ms=init_ms,
            warm_ms=warm_ms,
            offline_render_ms=(perf_counter() - began) * 1000,
        )
        with record.open("x") as f:
            json.dump(rec, f, indent=2, allow_nan=False)
        print(
            "samples",
            rec["samples"],
            "signals",
            len(rec["events"]),
            "cuts",
            len(rec["cuts"]),
            "seconds replaced",
            rec["edit_samples"] / RATE,
        )


if __name__ == "__main__":
    main()
