from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import sherpa_onnx


@dataclass(frozen=True)
class Detection:
    keyword: str
    word_start_s: float
    word_end_s: float
    audio_seen_s: float
    inference_ms: float

    @property
    def trailing_latency_ms(self) -> float:
        return (self.audio_seen_s - self.word_end_s) * 1000.0


class StreamingKeywordDetector:
    """Thin stateful wrapper around sherpa-onnx open-vocabulary KWS."""

    def __init__(
        self,
        model_dir: Path,
        keywords_file: Path,
        *,
        provider: str = "cpu",
        sample_rate: int = 16_000,
    ) -> None:
        chunk = "chunk-8-left-64"
        self.sample_rate = sample_rate
        self.samples_seen = 0
        self._timestamp_origin_s = 0.0
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(model_dir / f"encoder-epoch-13-avg-2-{chunk}.int8.onnx"),
            decoder=str(model_dir / f"decoder-epoch-13-avg-2-{chunk}.onnx"),
            joiner=str(model_dir / f"joiner-epoch-13-avg-2-{chunk}.int8.onnx"),
            keywords_file=str(keywords_file),
            num_threads=2,
            sample_rate=sample_rate,
            provider=provider,
            max_active_paths=4,
            num_trailing_blanks=1,
        )
        self._stream = self._spotter.create_stream()

    def feed(self, samples: np.ndarray) -> list[Detection]:
        samples = np.asarray(samples, dtype=np.float32)
        self.samples_seen += len(samples)
        self._stream.accept_waveform(self.sample_rate, samples)

        detections: list[Detection] = []
        inference_start = perf_counter()
        while self._spotter.is_ready(self._stream):
            step_start = perf_counter()
            self._spotter.decode_stream(self._stream)
            step_ms = (perf_counter() - step_start) * 1000.0
            # Fetch once: the Python convenience accessors each request a fresh
            # native result and can lose the token timestamps after a trigger.
            native_result = self._spotter.keyword_spotter.get_result(self._stream)
            keyword = native_result.keyword.strip()
            if not keyword:
                continue

            timestamps = [self._timestamp_origin_s + value for value in native_result.timestamps]
            if not timestamps:
                continue
            # Token timestamps denote token starts. Add one model frame to the
            # final timestamp; the censor pipeline adds a larger post-roll.
            detections.append(
                Detection(
                    keyword=keyword,
                    word_start_s=min(timestamps),
                    word_end_s=max(timestamps) + 0.04,
                    audio_seen_s=self.samples_seen / self.sample_rate,
                    inference_ms=step_ms,
                )
            )
            self._spotter.reset_stream(self._stream)
            self._timestamp_origin_s = self.samples_seen / self.sample_rate

        if detections:
            total_ms = (perf_counter() - inference_start) * 1000.0
            last = detections[-1]
            detections[-1] = Detection(
                keyword=last.keyword,
                word_start_s=last.word_start_s,
                word_end_s=last.word_end_s,
                audio_seen_s=last.audio_seen_s,
                inference_ms=total_ms,
            )
        return detections

    def reset(self) -> None:
        """Discard an unfinished keyword hypothesis at an utterance boundary."""
        self._spotter.reset_stream(self._stream)
        self._timestamp_origin_s = self.samples_seen / self.sample_rate

    def finish(self) -> list[Detection]:
        self._stream.input_finished()
        detections: list[Detection] = []
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            native_result = self._spotter.keyword_spotter.get_result(self._stream)
            keyword = native_result.keyword.strip()
            if keyword:
                timestamps = [
                    self._timestamp_origin_s + value for value in native_result.timestamps
                ]
                detections.append(
                    Detection(
                        keyword=keyword,
                        word_start_s=min(timestamps),
                        word_end_s=max(timestamps) + 0.04,
                        audio_seen_s=self.samples_seen / self.sample_rate,
                        inference_ms=0.0,
                    )
                )
                self._spotter.reset_stream(self._stream)
                self._timestamp_origin_s = self.samples_seen / self.sample_rate
        return detections
