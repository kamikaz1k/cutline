from __future__ import annotations

import argparse
import json
import queue
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import sounddevice as sd
import soundfile as sf

from .audio_buffer import DelayedAudioBuffer
from .detector import Detection, StreamingKeywordDetector
from .retention import cleanup_sessions
from .segmentation import SilenceResetGate


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"


def _device(value: str | None) -> str | int | None:
    if value is None:
        return None
    return int(value) if value.isdigit() else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Listen for configured keywords and save/optionally play censored audio."
    )
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--input-device", help="Input device index or name")
    parser.add_argument("--output-device", help="Output device index or name")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds; 0 runs until Ctrl-C")
    parser.add_argument("--monitor", action="store_true", help="Play the delayed censored stream")
    parser.add_argument("--delay-ms", type=float, default=750.0)
    parser.add_argument("--chunk-ms", type=float, default=40.0)
    parser.add_argument("--silence-reset-ms", type=float, default=350.0)
    parser.add_argument("--silence-threshold-db", type=float, default=-35.0)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--keywords", type=Path, default=ROOT / "keywords.txt")
    parser.add_argument("--provider", choices=("cpu", "coreml"), default="cpu")
    parser.add_argument(
        "--keep-for-eval",
        action="store_true",
        help="Pin this session so automatic cleanup never removes it",
    )
    parser.add_argument("--retention-days", type=float, default=7.0)
    parser.add_argument("--keep-recent", type=int, default=8)
    parser.add_argument("--no-auto-cleanup", action="store_true")
    parser.add_argument(
        "--recording",
        type=Path,
        help="Censored WAV path; default is a unique session filename",
    )
    parser.add_argument(
        "--raw-recording",
        type=Path,
        help="Raw microphone WAV path; default is a unique session filename",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="JSON report path; default is a unique session filename",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return

    session_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    artifact_dir = ROOT / "artifacts"
    recording_path = args.recording or artifact_dir / f"live-{session_id}-censored.wav"
    raw_recording_path = args.raw_recording or artifact_dir / f"live-{session_id}-raw.wav"
    report_path = args.report or artifact_dir / f"live-{session_id}-report.json"

    sample_rate = 16_000
    blocksize = int(sample_rate * args.chunk_ms / 1000.0)
    input_device = _device(args.input_device)
    output_device = _device(args.output_device)
    input_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
    callback_errors: list[str] = []

    def input_callback(indata, frames, time_info, status) -> None:
        del frames, time_info
        if status:
            callback_errors.append(str(status))
        try:
            input_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            callback_errors.append("input queue overflow; audio block dropped")

    load_start = perf_counter()
    detector = StreamingKeywordDetector(
        model_dir=args.model_dir,
        keywords_file=args.keywords,
        provider=args.provider,
        sample_rate=sample_rate,
    )
    model_load_ms = (perf_counter() - load_start) * 1000.0
    delayed_audio = DelayedAudioBuffer(sample_rate, args.delay_ms)
    silence_gate = SilenceResetGate(
        sample_rate,
        threshold_db=args.silence_threshold_db,
        reset_after_ms=args.silence_reset_ms,
    )
    emitted_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    events: list[dict] = []
    silence_resets: list[float] = []
    captured_samples = 0
    output_stream: sd.OutputStream | None = None

    def process_detection(detection: Detection) -> None:
        censor_start = max(0.0, detection.word_start_s - 0.060)
        censor_end = detection.word_end_s + 0.180
        playout_cursor = max(0.0, detection.audio_seen_s - args.delay_ms / 1000.0)
        margin_ms = (censor_start - playout_cursor) * 1000.0
        stale = margin_ms < 0
        deadline_met = not stale and delayed_audio.censor(censor_start, censor_end)
        disposition = (
            "STALE REJECTED"
            if stale
            else "BEEP SCHEDULED"
            if deadline_met
            else "BUFFER REJECTED"
        )
        event = {
            "keyword": detection.keyword,
            "word_start_s": detection.word_start_s,
            "word_end_s": detection.word_end_s,
            "detected_after_audio_s": detection.audio_seen_s,
            "trailing_latency_ms": detection.trailing_latency_ms,
            "inference_ms": detection.inference_ms,
            "playout_cursor_s": playout_cursor,
            "deadline_margin_ms": margin_ms,
            "deadline_met": deadline_met,
            "stale_rejected": stale,
            "disposition": disposition.lower().replace(" ", "_"),
        }
        events.append(event)
        print(
            f"\n[{detection.audio_seen_s:7.2f}s] {detection.keyword:<16} "
            f"word={detection.word_start_s:.2f}–{detection.word_end_s:.2f}s  "
            f"trailing={detection.trailing_latency_ms:.0f}ms  "
            f"margin={margin_ms:+.0f}ms  {disposition}",
            flush=True,
        )

    def emit_ready() -> None:
        nonlocal output_stream
        ready = delayed_audio.pop_ready()
        if not len(ready):
            return
        emitted_chunks.append(ready)
        if args.monitor:
            if output_stream is None:
                output_stream = sd.OutputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=blocksize,
                    device=output_device,
                )
                output_stream.start()
            output_stream.write(ready.reshape(-1, 1))

    def process_chunk(chunk: np.ndarray) -> None:
        delayed_audio.push(chunk)
        for detection in detector.feed(chunk):
            process_detection(detection)
        if silence_gate.observe(chunk):
            detector.reset()
            reset_at = detector.samples_seen / sample_rate
            silence_resets.append(reset_at)
            print(f"[{reset_at:7.2f}s] silence boundary — hypothesis reset", flush=True)
        emit_ready()

    print(
        f"Ready in {model_load_ms:.0f} ms. Listening at 16 kHz with "
        f"{args.delay_ms:.0f} ms delay and {args.silence_reset_ms:.0f} ms silence reset. "
        "Press Ctrl-C to stop."
    )
    if args.monitor:
        print("Monitor enabled: use headphones to prevent feedback.")
    else:
        print("Monitor disabled: detections print live; censored audio is saved afterward.")

    started = perf_counter()
    last_status_second = -1
    input_stream = sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        device=input_device,
        callback=input_callback,
    )

    try:
        input_stream.start()
        while args.duration <= 0 or perf_counter() - started < args.duration:
            chunk = input_queue.get(timeout=0.5)
            captured_samples += len(chunk)
            raw_chunks.append(chunk)
            process_chunk(chunk)

            elapsed_second = int(captured_samples / sample_rate)
            if elapsed_second and elapsed_second % 5 == 0 and elapsed_second != last_status_second:
                last_status_second = elapsed_second
                print(f"[{elapsed_second:7.2f}s] listening — {len(events)} detection(s)", flush=True)
    except KeyboardInterrupt:
        print("\nStopping…")
    except queue.Empty:
        callback_errors.append("no microphone frames received for 500 ms")
    finally:
        input_stream.stop()
        input_stream.close()

    # Supply normal trailing silence so the detector and 750 ms playout buffer
    # can finish the last spoken word after capture stops.
    tail_chunks = int(np.ceil((args.delay_ms / 1000.0 + 0.24) * sample_rate / blocksize))
    for _ in range(tail_chunks):
        silence = np.zeros(blocksize, dtype=np.float32)
        process_chunk(silence)
    for detection in detector.finish():
        process_detection(detection)

    remaining = delayed_audio.flush()
    if len(remaining):
        emitted_chunks.append(remaining)
        if args.monitor and output_stream is not None:
            output_stream.write(remaining.reshape(-1, 1))
    if output_stream is not None:
        output_stream.stop()
        output_stream.close()

    output = np.concatenate(emitted_chunks)[:captured_samples] if emitted_chunks else np.empty(0)
    raw_output = np.concatenate(raw_chunks) if raw_chunks else np.empty(0)
    recording_path.parent.mkdir(parents=True, exist_ok=True)
    raw_recording_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(recording_path, output, sample_rate, subtype="PCM_16")
    sf.write(raw_recording_path, raw_output, sample_rate, subtype="PCM_16")
    on_time_count = sum(1 for event in events if event["deadline_met"])
    stale_count = sum(1 for event in events if event["stale_rejected"])
    payload = {
        "session_id": session_id,
        "keep_for_eval": args.keep_for_eval,
        "duration_s": captured_samples / sample_rate,
        "configured_delay_ms": args.delay_ms,
        "chunk_ms": args.chunk_ms,
        "provider": args.provider,
        "model_load_ms": model_load_ms,
        "monitor_enabled": args.monitor,
        "silence_reset_ms": args.silence_reset_ms,
        "silence_threshold_db": args.silence_threshold_db,
        "silence_reset_times_s": silence_resets,
        "raw_recording": str(raw_recording_path),
        "censored_recording": str(recording_path),
        "input_device": str(input_device if input_device is not None else sd.default.device[0]),
        "output_device": str(output_device if output_device is not None else sd.default.device[1]),
        "events": events,
        "on_time_detections": on_time_count,
        "stale_rejections": stale_count,
        "callback_errors": callback_errors,
        "all_detected_deadlines_met": None if not events else stale_count == 0,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n")
    cleanup = None
    if not args.no_auto_cleanup:
        cleanup = cleanup_sessions(
            artifact_dir,
            retention_days=args.retention_days,
            keep_recent=args.keep_recent,
            apply=True,
        )
    print(
        f"Saved {captured_samples / sample_rate:.1f}s raw: {raw_recording_path}\n"
        f"Censored: {recording_path}\n"
        f"Report: {report_path}\n"
        f"Detections: {len(events)} ({on_time_count} on time, {stale_count} stale); "
        f"silence resets: {len(silence_resets)}; callback errors: {len(callback_errors)}"
    )
    if cleanup and cleanup.deleted_files:
        print(
            f"Retention cleanup removed {cleanup.deleted_files} old file(s), "
            f"reclaiming {cleanup.reclaimed_bytes / (1024 * 1024):.2f} MiB."
        )


if __name__ == "__main__":
    main()
