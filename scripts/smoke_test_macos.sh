#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
PROJECT_DIR=${SCRIPT_DIR:h}
FIXTURE_AIFF=/tmp/realtime-censor-positive.aiff
FIXTURE_WAV=/tmp/realtime-censor-positive-16k.wav

cd "$PROJECT_DIR"
mkdir -p artifacts

say -v Samantha -r 150 -o "$FIXTURE_AIFF" \
  "Damn. Fuck. Fucking. Shit. Bitch. Asshole."
afconvert -f WAVE -d LEI16@16000 -c 1 "$FIXTURE_AIFF" "$FIXTURE_WAV"

.venv/bin/python -m unittest discover -s tests -v
.venv/bin/censor-poc "$FIXTURE_WAV" \
  --delay-ms 750 \
  --chunk-ms 40 \
  --realtime \
  --output artifacts/positive-censored-750ms-realtime.wav \
  --report artifacts/report-positive-750ms-realtime.json

