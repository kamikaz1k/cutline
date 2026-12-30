from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import soundfile as sf

from .audio_buffer import DelayedAudioBuffer
from .detector import Detection, StreamingKeywordDetector
from .segmentation import SilenceResetGate


@dataclass(frozen=True)
class CensorEvent:
    keyword: str
    word_start_s: float
    word_end_s: float
    detected_after_audio_s: float
    trailing_latency_ms: float
    inference_ms: float
    playout_cursor_s: float
    deadline_margin_ms: float
    deadline_met: bool
    stale_rejected: bool
    disposition: str
    censor_start_s: float
    censor_end_s: float


@dataclass(frozen=True)
class RunReport:
    input: str
    output: str
    provider: str
    configured_delay_ms: float
    chunk_ms: float
    realtime_pacing: bool
    duration_s: float
    model_load_ms: float
    processing_wall_s: float
    realtime_factor: float
    silence_reset_ms: float
    silence_threshold_db: float
    silence_reset_times_s: list[float]
    events: list[CensorEvent]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["on_time_detections"] = sum(event.deadline_met for event in self.events)
        result["stale_rejections"] = sum(event.stale_rejected for event in self.events)
        result["all_deadlines_met"] = None if not self.events else all(
            event.deadline_met for event in self.events
        )
        return result


def run_file(
    input_path: Path,
    output_path: Path,
    model_dir: Path,
    keywords_file: Path,
    *,
    delay_ms: float = 750.0,
    chunk_ms: float = 80.0,
    provider: str = "cpu",
    realtime: bool = False,
    pre_roll_ms: float = 60.0,
    post_roll_ms: float = 180.0,
    silence_reset_ms: float = 350.0,
    silence_threshold_db: float = -35.0,
) -> RunReport:
    audio, sample_rate = sf.read(input_path, dtype="float32", always_2d=False)
    if audio.ndim != 1 or sample_rate != 16_000:
        raise ValueError("Input must be mono 16 kHz audio")

    load_start = perf_counter()
    detector = StreamingKeywordDetector(
        model_dir=model_dir,
        keywords_file=keywords_file,
        provider=provider,
        sample_rate=sample_rate,
    )
    model_load_ms = (perf_counter() - load_start) * 1000.0
    delayed_audio = DelayedAudioBuffer(sample_rate=sample_rate, delay_ms=delay_ms)
    silence_gate = SilenceResetGate(
        sample_rate,
        threshold_db=silence_threshold_db,
        reset_after_ms=silence_reset_ms,
    )
    output_chunks: list[np.ndarray] = []
    chunk_samples = int(sample_rate * chunk_ms / 1000.0)
    delay_s = delay_ms / 1000.0
    events: list[CensorEvent] = []
    silence_reset_times_s: list[float] = []

    def handle(detection: Detection) -> None:
        censor_start = max(0.0, detection.word_start_s - pre_roll_ms / 1000.0)
        censor_end = detection.word_end_s + post_roll_ms / 1000.0
        playout_cursor = max(0.0, detection.audio_seen_s - delay_s)
        margin_ms = (censor_start - playout_cursor) * 1000.0
        stale = margin_ms < 0.0
        met = not stale
        if met:
            met = delayed_audio.censor(censor_start, censor_end)
        disposition = "stale_rejected" if stale else "beep_scheduled" if met else "buffer_rejected"
        events.append(
            CensorEvent(
                keyword=detection.keyword,
                word_start_s=detection.word_start_s,
                word_end_s=detection.word_end_s,
                detected_after_audio_s=detection.audio_seen_s,
                trailing_latency_ms=detection.trailing_latency_ms,
                inference_ms=detection.inference_ms,
                playout_cursor_s=playout_cursor,
                deadline_margin_ms=margin_ms,
                deadline_met=met,
                stale_rejected=stale,
                disposition=disposition,
                censor_start_s=censor_start,
                censor_end_s=censor_end,
            )
        )

    wall_start = perf_counter()
    for offset in range(0, len(audio), chunk_samples):
        chunk = audio[offset : offset + chunk_samples]
        chunk_start = perf_counter()
        delayed_audio.push(chunk)
        for detection in detector.feed(chunk):
            handle(detection)
        if silence_gate.observe(chunk):
            detector.reset()
            silence_reset_times_s.append(detector.samples_seen / sample_rate)
        output_chunks.append(delayed_audio.pop_ready())
        if realtime:
            remaining = len(chunk) / sample_rate - (perf_counter() - chunk_start)
            if remaining > 0:
                sleep(remaining)

    # Live audio naturally provides following frames. Padding lets the final
    # word in a finite fixture receive the same trailing context.
    tail = np.zeros(int(0.72 * sample_rate), dtype=np.float32)
    for offset in range(0, len(tail), chunk_samples):
        chunk = tail[offset : offset + chunk_samples]
        chunk_start = perf_counter()
        delayed_audio.push(chunk)
        for detection in detector.feed(chunk):
            handle(detection)
        if silence_gate.observe(chunk):
            detector.reset()
            silence_reset_times_s.append(detector.samples_seen / sample_rate)
        output_chunks.append(delayed_audio.pop_ready())
        if realtime:
            remaining = len(chunk) / sample_rate - (perf_counter() - chunk_start)
            if remaining > 0:
                sleep(remaining)
    for detection in detector.finish():
        handle(detection)

    output_chunks.append(delayed_audio.flush())
    wall_s = perf_counter() - wall_start
    output = np.concatenate(output_chunks)[: len(audio)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, output, sample_rate, subtype="PCM_16")
    duration_s = len(audio) / sample_rate
    return RunReport(
        input=str(input_path),
        output=str(output_path),
        provider=provider,
        configured_delay_ms=delay_ms,
        chunk_ms=chunk_ms,
        realtime_pacing=realtime,
        duration_s=duration_s,
        model_load_ms=model_load_ms,
        processing_wall_s=wall_s,
        realtime_factor=duration_s / wall_s if wall_s else float("inf"),
        silence_reset_ms=silence_reset_ms,
        silence_threshold_db=silence_threshold_db,
        silence_reset_times_s=silence_reset_times_s,
        events=events,
    )
