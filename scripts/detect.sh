#!/bin/bash
# Emit target events to stdout. No microphone, playback, transcript or networking.
set -euo pipefail
if (( $# < 2 )); then
  printf 'Usage: %s MODE AUDIO_PATH_OR_DASH [--bits 4|8|16] [--no-flush]\n' "$0" >&2
  printf 'Modes: head strict balanced assisted combo blend blendtext staged stagedtext compact student labels studentstrict labelsstrict\n' >&2
  exit 2
fi
mode=$1
source_audio=$2
shift 2
case "$source_audio" in
  -|/*) ;;
  *) source_audio="$PWD/$source_audio" ;;
esac
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$mode" in
  labels|student|labelsstrict|studentstrict)
    runner=${CUTLINE_CPU_PYTHON:-.trainenv/bin/python} ;;
  head|strict|balanced|assisted|combo|blend|blendtext|staged|stagedtext|compact)
    runner=${CUTLINE_MLX_PYTHON:-.mlxenv/bin/python}
    if [[ ! -x "$runner" && -z "${CUTLINE_MLX_PYTHON:-}" ]]; then
      runner=../lfm-audio-inference-lab/.venv/bin/python
    fi ;;
  *) echo 'Unknown mode. See docs/DETECTION.md.' >&2; exit 2 ;;
esac
if [[ ! -x "$runner" ]]; then
  echo 'Missing local speech environment. See docs/DETECTION.md.' >&2
  exit 2
fi
if [[ "$source_audio" == - ]]; then
  exec "$runner" -u -m detection.signal --mode "$mode" --stdin "$@"
elif [[ ! -f "$source_audio" ]]; then
  echo 'Expected a local audio file or a dash for streaming PCM.' >&2
  exit 2
elif command -v ffmpeg >/dev/null; then
  ffmpeg -nostdin -loglevel error -protocol_whitelist file,pipe -threads 1 -i "$source_audio" -map 0:a:0 -vn -sn -ac 1 -ar 16000 -f s16le pipe:1 |
    "$runner" -u -m detection.signal --mode "$mode" --stdin "$@"
else
  exec "$runner" -u -m detection.signal --mode "$mode" --wav "$source_audio" "$@"
fi
