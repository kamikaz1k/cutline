from __future__ import annotations

import numpy as np


class DelayedAudioBuffer:
    """A bounded PCM playout buffer whose unreleased samples can be censored."""

    def __init__(self, sample_rate: int, delay_ms: float) -> None:
        self.sample_rate = sample_rate
        self.delay_samples = int(sample_rate * delay_ms / 1000.0)
        self._samples = np.empty(0, dtype=np.float32)
        self._start_sample = 0
        self._received_samples = 0
        self._censor_ranges: list[tuple[int, int, float]] = []

    @property
    def playout_cursor_s(self) -> float:
        return self._start_sample / self.sample_rate

    def push(self, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype=np.float32)
        self._samples = np.concatenate((self._samples, values))
        self._received_samples += len(values)
        for interval in self._censor_ranges:
            self._apply_interval(*interval)

    def censor(
        self,
        start_s: float,
        end_s: float,
        *,
        frequency_hz: float = 1_000.0,
    ) -> bool:
        absolute_start = max(0, int(start_s * self.sample_rate))
        absolute_end = int(end_s * self.sample_rate)
        if absolute_start < self._start_sample:
            return False
        interval = (absolute_start, absolute_end, frequency_hz)
        self._censor_ranges.append(interval)
        self._apply_interval(*interval)
        return True

    def _apply_interval(
        self,
        absolute_start: int,
        absolute_end: int,
        frequency_hz: float,
    ) -> None:
        overlap_start = max(absolute_start, self._start_sample)
        overlap_end = min(absolute_end, self._received_samples)
        if overlap_end <= overlap_start:
            return
        local_start = overlap_start - self._start_sample
        local_end = overlap_end - self._start_sample
        count = overlap_end - overlap_start
        phase_start = overlap_start - absolute_start
        t = (phase_start + np.arange(count, dtype=np.float32)) / self.sample_rate
        source = self._samples[local_start:local_end]
        peak = max(float(np.max(np.abs(source))), 0.18)
        tone = np.sin(2.0 * np.pi * frequency_hz * t) * min(peak, 0.65)
        fade = min(int(0.008 * self.sample_rate), count // 2)
        if fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if overlap_start == absolute_start:
                tone[:fade] *= ramp
            if overlap_end == absolute_end:
                tone[-fade:] *= ramp[::-1]
        self._samples[local_start:local_end] = tone

    def pop_ready(self) -> np.ndarray:
        ready_through = max(
            self._start_sample,
            self._received_samples - self.delay_samples,
        )
        count = min(len(self._samples), ready_through - self._start_sample)
        if count <= 0:
            return np.empty(0, dtype=np.float32)
        output = self._samples[:count].copy()
        self._samples = self._samples[count:]
        self._start_sample += count
        self._censor_ranges = [
            interval for interval in self._censor_ranges if interval[1] > self._start_sample
        ]
        return output

    def flush(self) -> np.ndarray:
        output = self._samples.copy()
        self._start_sample += len(self._samples)
        self._samples = np.empty(0, dtype=np.float32)
        return output
