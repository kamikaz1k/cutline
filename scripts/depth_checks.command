#!/bin/sh
# Offline inference only. Each process inherits a lower scheduling priority.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=.phonemeenv OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec nice -n 12 .trainenv/bin/python -Bu -m detection.depth.replay "$@"
