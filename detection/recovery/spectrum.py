"""Extra per-20 ms measurements with no right padding or centered windows."""

import numpy as np

WINDOW = np.hanning(320).astype("f")
BANDS = 24
WIDTH = 4 * (BANDS + 4)


def _bank():
    edges = 700 * np.expm1(np.linspace(np.log1p(40 / 700), np.log1p(7900 / 700), BANDS + 2))
    hz = np.fft.rfftfreq(320, 1 / 16000)[:, None]
    a, b, c = edges[:-2], edges[1:-1], edges[2:]
    filt = np.maximum(0, np.minimum((hz - a) / (b - a), (c - hz) / (c - b)))
    return (filt / filt.sum(axis=0)).astype("f")


BANK = _bank()


def spectral(raw):
    """24 centered log-mel energies plus level, sign changes, tilt and flatness."""
    if raw.shape[-1] != 1280 or raw.dtype != np.float32:
        raise ValueError("Expected a multiple of one 80 ms PCM update")
    x = raw.reshape(-1, 320)
    x = x - x.mean(axis=1, keepdims=True)
    power = np.square(np.abs(np.fft.rfft(x * WINDOW, axis=1))).astype("f")
    bank = np.log(power @ BANK + np.float32(1e-7))
    centered = (bank - bank.mean(axis=1, keepdims=True)) * 8
    total = power[:, 1:].mean(axis=1)
    level = np.log(total + 1e-7) * 6
    sign = np.signbit(x)
    changes = (sign[:, 1:] != sign[:, :-1]).mean(axis=1) * 180
    tilt = (bank[:, :9].mean(axis=1) - bank[:, -9:].mean(axis=1)) * 7
    flatness = (bank.mean(axis=1) - np.log(np.exp(bank).mean(axis=1))) * 12
    y = np.column_stack((centered, level, changes, tilt, flatness))
    return np.clip(np.rint(y), -127, 127).astype(np.int8).reshape(*raw.shape[:-1], WIDTH)
