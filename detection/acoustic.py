"""80-channel acoustic input with no utterance statistics or future normalization."""

from functools import lru_cache
import numpy as np
from scipy.fft import rfft

from .tokens import steps

BINS = 80
STAGES = ((96, (1,)), (160, (1, 2)), (224, (1, 1, 2, 3, 5)))
RATE = 16000
HOP = 160
HALF = 200
FIRST = 320
PER = 1280
FLOOR = np.float32(2**-24)
W = np.hanning(HALF * 2).astype(np.float32)


@lru_cache(maxsize=1)
def bank():
    # Triangular Slaney mel filters with unit-area normalization.
    top = 15.0 + np.log(7.9) / np.log(6.4) * 27
    m = np.linspace(0, top, BINS + 2)
    edges = np.where(m <= 15, m * (200 / 3), 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    f = np.fft.rfftfreq(512, 1 / RATE)[:, None]
    up = (f - edges[:-2]) / np.diff(edges)[:-1]
    down = (edges[2:] - f) / np.diff(edges)[1:]
    return (np.maximum(0, np.minimum(up, down)) * 2 / (edges[2:] - edges[:-2])).astype(np.float32)


def spectral(raw):
    """First spectral center is at sample 201, leaving one sample for emphasis."""
    x = raw[1:] - np.float32(0.97) * raw[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(x, HALF * 2)[::HOP]
    spec = rfft(frames * W, n=512, workers=1)
    power = spec.real**2 + spec.imag**2
    vals = np.log1p((power @ bank()) / FLOOR) * 10
    return np.rint(vals).clip(0, 255).astype(np.uint8)


def extract(x, frames=None):
    """Eight consecutive spectra per model step, the last centered every 80 ms."""
    n = frames or steps(len(x))
    if x.ndim != 1 or not len(x) or n < 1:
        raise ValueError("Invalid PCM")
    left = 7 * HOP + HALF + 1
    used = (n - 1) * PER + HALF
    raw = np.pad(x[:used].astype(np.float32, copy=False), (left, max(0, used - len(x))))
    mel = spectral(raw)
    return mel.reshape(n, 8, BINS)


class OnlineMel:
    def __init__(self):
        self.tail = None

    def step(self, x):
        if x.ndim != 1 or len(x) != (FIRST if self.tail is None else PER):
            raise ValueError("Unexpected audio block")
        left = np.zeros(7 * HOP + HALF + 1, np.float32) if self.tail is None else self.tail
        raw = np.concatenate((left, x))
        self.tail = raw[-(HALF + 1 + FIRST - HOP) :].copy()
        mel = spectral(raw)
        if mel.shape != (8, BINS):
            raise ValueError("Invalid spectral frame count")
        return mel
