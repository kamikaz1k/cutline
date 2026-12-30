"""Streaming adapter for the unmodified Earlybird-29M release. No reference labels."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL

MODEL = Path(__file__).resolve().parents[1] / "models/detection/earlybird"
REVISION = "b24d6bd6b92ab2a0ef31e438b775662d495c0860"
CHECKPOINT = "ef56c731f5270515e27f2fbd32a95b86b47b34874a58fccd1800d4f154695be2"
SOURCE = "39eb700e0e968adf850f3fb88abba0e00f011590"
STEP = 1280
HOP = 60  # 4.80 s of new audio per decoder
WARM = 20  # 1.60 s of concurrent, past-only context at handoff
COOLDOWN = 720


def verify():
    info = json.loads((MODEL / "hf-info.json").read_bytes())
    assert info["sha"] == REVISION and info["id"] == "sahilmahendrakar/Earlybird-29M"
    hashes = {}
    for row in info["siblings"]:
        name = row["rfilename"]
        if "/" in name or name.startswith("."):
            continue
        raw = (MODEL / name).read_bytes()
        assert len(raw) == row["size"]
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if "lfs" in row:
            assert hashes[name] == row["lfs"]["sha256"] == CHECKPOINT
        else:
            obj = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            assert obj == row["blobId"]
            if name == "earlybird.py":
                assert obj == SOURCE
    assert hashes["earlybird.safetensors"] == CHECKPOINT and "earlybird.py" in hashes
    return hashes


def load():
    """No network requests, even for tokenizer/config lookups."""
    hashes = verify()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location("stock_earlybird", MODEL / "earlybird.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.Earlybird.from_pretrained(str(MODEL), threads=1)
    assert not model.model.training and module.STEP == STEP
    return model, hashes


def evidence(words):
    """Only target forms, with their within-update word index and raw confidence."""
    output = []
    for index, (surface, confidence) in enumerate(words):
        for token in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", surface.lower()):
            if token in LABEL:
                output.append((LABEL[token], index, float(confidence), token))
    return output


class Windows:
    """Expose one hypothesis per tick. Warm a fresh decoder before switching.

    Window zero serves 80 ticks. Window one sees ticks 61-140 and serves
    81-140. Window two sees ticks 121-200, etc. Hidden updates only prime
    the per-window high-water mark. No clip boundaries or future samples.
    """

    def __init__(self, model, guesses=0):
        self.model = model
        self.guesses = guesses
        self.sessions = {}
        self.index = 0

    def push(self, x):
        if x.shape != (STEP,) or x.dtype != np.float32:
            raise ValueError("Expected exactly 80 ms of mono float32 PCM")
        step = self.index
        if step % HOP == 0:
            self.sessions[step // HOP] = self.model.stream(guess=self.guesses)
        active = max(0, (step - WARM) // HOP)
        self.sessions.pop(active - 1, None)
        updates = []
        for key, stream in self.sessions.items():
            (u,) = stream.feed(x)
            updates.append((key, evidence(u.words), evidence(u.guess)))
        self.index += 1
        assert updates[0][0] == active
        return updates


class Alerts:
    """Match the app's per-class high water mark and refractory time.

    The primary path uses no confidence cutoff and no next-word guesses.
    The optional policies are counterfactuals on the same saved hypotheses.
    """

    def __init__(self, threshold=0.0, guess_threshold=None):
        self.threshold = threshold
        self.guess_threshold = guess_threshold
        self.next_allowed = Counter()
        self.seen = {}

    def push(self, updates, tick):
        found = []
        self.seen.pop(updates[0][0] - 1, None)
        for n, (key, words, guesses) in enumerate(updates):
            seen = self.seen.setdefault(key, Counter())
            counts = Counter()
            for is_guess, entries in enumerate((words, guesses)):
                if is_guess and self.guess_threshold is None:
                    break
                for label, _, conf, _ in entries:
                    counts[label] += 1
                    if counts[label] <= seen[label]:
                        continue
                    if conf < (self.guess_threshold if is_guess else self.threshold):
                        continue
                    seen[label] = counts[label]
                    if n or tick < self.next_allowed[label]:
                        continue
                    self.next_allowed[label] = tick + COOLDOWN
                    found.append((label, conf, bool(is_guess)))
        return found


def block_stream(pcm, total_steps, phase=20):
    """Pad the first step on the LEFT to match the reference timestamp grid.

    At phase 20, the first step sees only 320 real samples, then 1,280 each.
    At phase 80 it sees 1,280 from the start. Never pad from future speech.
    """
    if not 0 < phase <= 80:
        raise ValueError("Invalid first tick")
    left = STEP - phase * 16
    if len(pcm) + left > total_steps * STEP:
        raise ValueError("Insufficient steps")
    data = np.zeros(total_steps * STEP, np.float32)
    data[left : left + len(pcm)] = pcm
    return data.reshape(-1, STEP)
