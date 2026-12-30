"""Bounded 20 ms streaming inference and irreversible playout decisions."""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .data import read
from .level import Level
from .model import HOP, SPAN, WINDOW, restore
from .vocabulary import RATE

STEP = 2
BLOCK = HOP * STEP


@dataclass(frozen=True)
class Policy:
    threshold: float = 0.85
    hits: int = 3
    pre_ms: int = 110
    post_ms: int = 120
    reserve_ms: int = 10

    def __post_init__(self):
        if (
            not 0 < self.threshold < 1
            or self.hits < 1
            or min(self.pre_ms, self.post_ms, self.reserve_ms) < 0
        ):
            raise ValueError("Invalid detector policy")


@dataclass
class Event:
    label: int
    frame: int
    seen_ms: int
    score: float
    end_frame: int
    updates: list[tuple[int, int]] = field(default_factory=list, repr=False)


class Gate:
    """Hysteresis debounces jitter. Emit updates while a word continues."""

    def __init__(self, policy):
        self.policy = policy
        self.events = []
        self.label = self.count = 0
        self.active = None

    def push(self, frame, seen_ms, probs):
        label = int(probs.argmax())
        score = float(probs[label])
        if self.active is not None:
            if probs[self.active.label] >= 0.30:
                self.active.end_frame = frame
                self.active.updates.append((frame, seen_ms))
                return self.active
            if frame - self.active.end_frame < 4 and (not label or score < self.policy.threshold):
                return None
            self.active = None
            self.count = 0
        if label == 0 or score < self.policy.threshold:
            self.count = 0
            return None
        self.count = self.count + 1 if self.label == label else 1
        self.label = label
        if self.count >= self.policy.hits:
            self.active = Event(label, frame - self.count + 1, seen_ms, round(score, 6), frame)
            self.active.updates.append((frame, seen_ms))
            self.events.append(self.active)
            return self.active
        return None


def first_seen_ms(right):
    needed = right * HOP + WINDOW // 2 + (STEP - 1) * HOP
    return ((needed + BLOCK - 1) // BLOCK) * 20


def interval(event, policy, delay, seen=None, end=None):
    """One proposed mask, clamped to audio that can still be changed."""
    decision = event.seen_ms if seen is None else seen
    last = event.end_frame if end is None else end
    start = max(event.frame * 10 - policy.pre_ms, decision + policy.reserve_ms - delay, 0)
    return start, last * 10 + policy.post_ms


def proposals(event, policy, delay):
    # A newly extended end is available only at that update's decision time.
    # Reusing the initial trigger time would overstate coverage at low delays.
    for frame, seen in event.updates or [(event.end_frame, event.seen_ms)]:
        yield interval(event, policy, delay, seen, frame)


def event_summary(event):
    return {k: v for k, v in vars(event).items() if k != "updates"}


class Scores:
    def __init__(self, model, front, right):
        self.model = model
        self.front = front
        self.right = right
        self.level = Level() if front.agc else None
        self.seen_ms = 0
        self.index = 0
        # The MFCC centered at -10 ms includes 40 samples of the live input.
        # Only windows ending entirely before sample zero may be precomputed.
        left = SPAN - 1 - right
        primed = max(0, left - 1)
        self.pending = torch.zeros(WINDOW // 2 + (left - primed) * HOP)
        silence = front(torch.zeros(WINDOW))
        self.history = silence.expand(*silence.shape[:-1], primed)

    @torch.inference_mode()
    def push(self, samples):
        if samples.shape != (BLOCK,):
            raise ValueError("Expected a 20 ms block")
        if self.level is not None:
            samples = self.level.push(samples)
        self.pending = torch.cat((self.pending, torch.as_tensor(samples, dtype=torch.float32)))
        self.seen_ms += 20
        if self.seen_ms < first_seen_ms(self.right) + self.index * 10:
            return None
        new = SPAN + STEP - 1 - self.history.shape[-1]
        features = self.front(self.pending[: (new - 1) * HOP + WINDOW])
        self.pending = self.pending[new * HOP :]
        x = torch.cat((self.history, features), -1)
        self.history = x[..., STEP:]
        self.index += STEP
        return self.model(x.reshape(-1, 64, x.shape[-1])).mean(0).softmax(0).T.numpy()


class Playout:
    """Keep only unreleased PCM and a parallel replacement mask."""

    def __init__(self, delay, mode):
        if delay < 0 or mode not in ("beep", "mute"):
            raise ValueError("Invalid playout settings")
        self.delay = delay * RATE // 1000
        self.mode = mode
        self.cursor = 0
        self.pcm = np.zeros(0, dtype=np.float32)
        self.pending = []
        self.intervals = []

    def push(self, samples, ranges):
        self.pcm = np.concatenate((self.pcm, samples))
        # Coalesce pending masks so overlapping updates do not restart the tone.
        for a, b in ranges:
            a, b = a * 16, b * 16
            if b <= a:
                continue
            if self.pending and a <= self.pending[-1][1]:
                self.pending[-1] = (self.pending[-1][0], max(b, self.pending[-1][1]))
            else:
                self.pending.append((a, b))
        count = max(0, len(self.pcm) - self.delay)
        out = self.pcm[:count].copy()
        end = self.cursor + count
        for a, b in self.pending:
            lo, hi = max(self.cursor, a), min(end, b)
            if lo >= hi:
                continue
            if self.intervals and lo <= self.intervals[-1][1]:
                self.intervals[-1][1] = max(hi, self.intervals[-1][1])
            else:
                self.intervals.append([lo, hi])
            target = out[lo - self.cursor : hi - self.cursor]
            if self.mode == "mute":
                target.fill(0.0)
            else:
                t = np.arange(lo, hi)
                ramp = np.clip(np.minimum(t - a, b - 1 - t) / 80, 0, 1)
                target[:] = 0.14 * np.sin(2 * np.pi * (t % 16) / 16) * ramp
        self.pending = [(a, b) for a, b in self.pending if b > end]
        self.cursor = end
        self.pcm = self.pcm[count:]
        return out


def replay(audio, model, front, right, policy, delay, mode="beep", pace=False):
    detector, gate = Scores(model, front, right), Gate(policy)
    buffer = Playout(delay, mode)
    out, costs = [], []
    tail = max(delay, first_seen_ms(right) + policy.hits * 10 + 40)
    padded = np.pad(audio, (0, 16 * tail + (-len(audio) - 16 * tail) % BLOCK))
    start = time.perf_counter()
    for i in range(0, len(padded), BLOCK):
        t = time.perf_counter()
        block = padded[i : i + BLOCK]
        probs = detector.push(block)
        ranges = []
        if probs is not None:
            for j, p in enumerate(probs):
                frame = detector.index - STEP + j
                if frame * HOP >= len(audio):
                    break
                event = gate.push(frame, detector.seen_ms, p)
                if event:
                    ranges.append(interval(event, policy, delay, detector.seen_ms))
        released = buffer.push(block, ranges)
        if len(released):
            out.append(released)
        costs.append(1000 * (time.perf_counter() - t))
        if pace:
            time.sleep(max(0, start + (i + BLOCK) / RATE - time.perf_counter()))
    report = dict(
        delay_ms=delay,
        right_frames=right,
        policy=asdict(policy),
        mode=mode,
        input_seconds=len(audio) / RATE,
        elapsed_s=time.perf_counter() - start,
        paced=pace,
        p95_block_ms=float(np.percentile(costs, 95)),
        max_block_ms=max(costs),
        over_reserve=sum(c > policy.reserve_ms for c in costs),
        events=[event_summary(e) for e in gate.events],
        masks_s=[[a / RATE, min(b, len(audio)) / RATE] for a, b in buffer.intervals if a < len(audio)],
    )
    return np.concatenate(out)[: len(audio)], report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/matchbox/detector.pt"))
    p.add_argument("--delay", type=int, default=500)
    p.add_argument("--mode", choices=("beep", "mute"), default="beep")
    p.add_argument("--threshold", type=float)
    p.add_argument("--hits", type=int)
    p.add_argument("--views", type=int, choices=(1, 6))
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--pace", action="store_true")
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Use a separate output")
    torch.set_num_threads(1)
    settings = torch.load(args.model, map_location="cpu", weights_only=True)
    key = "quiet" if args.quiet else "preview"
    if args.quiet and key not in settings.get("policies", {}):
        p.error("This checkpoint has no quiet preset")
    policy = Policy(**settings.get("policies", {}).get(key, {}))
    if args.hits is not None:
        policy = replace(policy, hits=args.hits)
    if args.threshold is not None:
        policy = replace(policy, threshold=args.threshold)
    views = args.views or settings.get("views", 1)
    model, front, right = restore(args.model, views)
    replay(np.zeros(1600, np.float32), model, front, right, policy, args.delay)
    result, report = replay(
        read(args.input), model, front, right, policy, args.delay, args.mode, args.pace
    )
    report["views"] = views
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, result, RATE, subtype="PCM_16")
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
