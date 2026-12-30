#!/bin/sh
# Run explicitly from the command line. No jobs start when this file is sourced elsewhere.
set -eu
cd "$(dirname "$0")/.."
py=.trainenv/bin/python
case "${1:-}" in
    smoke)
        ./scripts/setup_matchbox.sh
        # A separate folder keeps a partial/small run independent of the full benchmark.
        "$py" -m matchbox.synthesize --root artifacts/matchbox/smoke --train 12 --dev 12 --test 12
        "$py" -m matchbox.train --data artifacts/matchbox/smoke --output models/matchbox/smoke.pt \
            --right 24 --epochs 6 --batch 32 --device "${DEVICE:-mps}"
        "$py" -m matchbox.evaluate models/matchbox/smoke.pt --sets smoke --split test
        ;;
    speech)
        ./scripts/setup_matchbox.sh --speech
        "$py" -m matchbox.synthesize --train 180 --dev 72 --test 48
        "$py" -m matchbox.corpora dev-clean
        "$py" -m matchbox.corpora test-clean
        "$py" -m matchbox.corpora cv
        "$py" -m matchbox.human
        "$py" -m matchbox.collected
        ;;
    expressive)
        if [ ! -x "$py" ]; then ./scripts/setup_matchbox.sh --speech; fi
        if [ -z "${MLX_PY:-}" ]; then
            MLX_PY=.voiceenv/bin/python
            if [ ! -x "$MLX_PY" ]; then uv venv --python 3.12 .voiceenv; fi
            uv pip install --python "$MLX_PY" -r matchbox/voice-requirements.txt
        fi
        "$py" scripts/fetch_expressive.py
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        "$MLX_PY" -m matchbox.expressive generate
        "$MLX_PY" -m matchbox.expressive retry
        "$py" -m matchbox.expressive align
        "$MLX_PY" -m matchbox.expressive generate --training
        "$py" -m matchbox.expressive align --training
        ;;
    interviews)
        # CORAAL, local noncommercial research only. Run speech first.
        "$py" -m scripts.interviews
        "$py" -m matchbox.interviews train
        "$py" -m matchbox.interviews eval
        ;;
    validation)
        "$py" -m scripts.call_sample
        "$py" -m scripts.conversations
        "$py" -m matchbox.conversations
        ;;
    teacher)
        # Only training clips. Bounded CPU batches avoid competing with a GPU run.
        "$py" -m matchbox.teacher --device cpu --batch 4 --sets cv-adapt kokoro voice-training libri
        ;;
    *)
        printf '%s\n' "Usage: scripts/prepare_matchbox.sh {smoke|speech|expressive|interviews|validation|teacher}" >&2
        exit 2
        ;;
esac
