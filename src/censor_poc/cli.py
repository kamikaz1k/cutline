from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_file


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure whether streaming keyword detection beats a delayed playout cursor."
    )
    parser.add_argument("input", type=Path, help="16 kHz mono WAV input")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "censored.wav")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--keywords", type=Path, default=ROOT / "keywords.txt")
    parser.add_argument("--delay-ms", type=float, default=750.0)
    parser.add_argument("--chunk-ms", type=float, default=80.0)
    parser.add_argument("--silence-reset-ms", type=float, default=350.0)
    parser.add_argument("--silence-threshold-db", type=float, default=-35.0)
    parser.add_argument("--provider", choices=("cpu", "coreml"), default="cpu")
    parser.add_argument("--realtime", action="store_true", help="Pace input at wall-clock speed")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts" / "report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_file(
        input_path=args.input,
        output_path=args.output,
        model_dir=args.model_dir,
        keywords_file=args.keywords,
        delay_ms=args.delay_ms,
        chunk_ms=args.chunk_ms,
        provider=args.provider,
        realtime=args.realtime,
        silence_reset_ms=args.silence_reset_ms,
        silence_threshold_db=args.silence_threshold_db,
    )
    payload = report.to_dict()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
