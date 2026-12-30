"""Causal 600 ms analysis gain. Never changes the audible source track."""

from collections import deque

import numpy as np

BLOCK = 320
HISTORY = 30
FLOOR = 0.003
TARGET = 0.045


def offline(samples):
    """Vectorized equivalent of Level.push, with zero-filled final block."""
    padded = np.pad(samples, (0, (-len(samples)) % BLOCK)).reshape(-1, BLOCK)
    energy = np.mean(np.square(padded, dtype=np.float64), axis=1)
    end = np.arange(1, len(energy) + 1)
    start = np.maximum(0, end - HISTORY)
    prefix = np.r_[0.0, np.cumsum(energy)]
    avg = (prefix[end] - prefix[start]) / (end - start)
    gain = np.clip(TARGET / np.sqrt(avg + FLOOR**2), 0.4, 12.0).astype(np.float32)
    return (padded * gain[:, None]).ravel()[: len(samples)]


class Level:
    def __init__(self):
        self.energies = deque(maxlen=HISTORY)

    def push(self, samples):
        self.energies.append(float(np.mean(np.square(samples, dtype=np.float64))))
        avg = sum(self.energies) / len(self.energies)
        gain = np.float32(np.clip(TARGET / np.sqrt(avg + FLOOR**2), 0.4, 12.0))
        return samples * gain
