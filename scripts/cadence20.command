#!/bin/sh
# Launch a private read-only page from local files. No model or cloud calls.
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=.phonemeenv HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ip=$(.trainenv/bin/python -B -c 'from listening.serve import addresses; print(addresses()[0])')
if /usr/bin/curl --noproxy '*' --silent --fail --max-time 3 --head "http://$ip:8772/" | grep -iq "server: Cutline"; then
  echo "Already running at http://$ip:8772/"
  exit 0
fi
if ! test -r artifacts/detection/cadence20/story.html; then
  .trainenv/bin/python -B -m detection.cadence.story
fi
exec .trainenv/bin/python -Bu -m detection.cadence.mix
