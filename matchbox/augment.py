"""Signal-level augmentation for room, channel and narrator variability."""

import numpy as np
from scipy import signal

from .data import read
from .vocabulary import RATE


def vary(row, rng):
    audio = read(row["path"])
    # Resample for modest joint pitch/speed variation. Map labels in the
    # same operation to avoid shifting the supervision.
    scale = int(rng.integers(86, 116))
    audio = signal.resample_poly(audio, scale, 100)
    events = [
        dict(e, start=e["start"] * scale / 100, end=e["end"] * scale / 100) for e in row["events"]
    ]
    if rng.random() < 0.5:
        tail = rng.normal(size=int(0.2 * RATE)) * np.exp(
            -np.arange(int(0.2 * RATE)) / rng.uniform(250, 850)
        )
        tail *= rng.uniform(0.12, 0.55) / np.linalg.norm(tail)
        tail[:50] = 0
        tail[0] = 1.0
        audio = signal.fftconvolve(audio, tail)[: len(audio)]
    if rng.random() < 0.5:
        sos = signal.butter(
            3, [rng.uniform(60, 300), rng.uniform(3100, 7600)], fs=RATE, btype="bandpass", output="sos"
        )
        audio = signal.sosfilt(sos, audio)
    if rng.random() < 0.85:
        noise = rng.normal(size=len(audio))
        if rng.random() < 0.6:
            noise = signal.lfilter([1.0], [1.0, -rng.uniform(0.65, 0.98)], noise)
        audio = audio + noise / noise.std() * audio.std() * 10 ** (-rng.uniform(9, 35) / 20)
    gain = 10 ** (rng.uniform(-14, 6) / 20)
    return dict(row, events=events), np.clip(audio * gain, -1, 1).astype(np.float32)


def in_context(row, background, rng):
    """Break a repeated prompt's association with the label by replacing
    distant context, retaining coarticulation around the aligned region.
    """
    target = row["events"][0]
    x = read(row["path"])
    a = max(0, round((target["start"] - rng.uniform(0.03, 0.19)) * RATE))
    b = min(len(x), round((target["end"] + rng.uniform(0.08, 0.25)) * RATE))
    snippet = x[a:b].copy()
    other = read(background["path"])
    base = np.resize(other, max(len(other), RATE * 2))
    length = max(round(2.2 * RATE), len(snippet) + RATE)
    start = int(rng.integers(0, max(1, len(base) - length + 1)))
    y = np.resize(base[start : start + length], length).copy()
    pos = int(rng.integers(RATE // 5, length - len(snippet) - RATE // 5))
    # Match voice energy coarsely. Preserve both clean and noisy transitions.
    gain = np.clip(snippet.std() / (y.std() + 1e-6), 0.3, 4.0)
    y *= gain * rng.uniform(0.35, 0.98)
    fade = min(320, len(snippet) // 3)
    window = np.ones(len(snippet), np.float32)
    window[:fade] = np.linspace(0, 1, fade)
    window[-fade:] = window[:fade][::-1]
    y[pos : pos + len(snippet)] *= 1 - window
    y[pos : pos + len(snippet)] += snippet * window
    offset = (pos - a) / RATE
    new = dict(target, start=target["start"] + offset, end=target["end"] + offset)
    return dict(row, events=[new]), np.clip(y, -1, 1)
