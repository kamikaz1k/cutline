#!/bin/zsh
# Start this Mac's private listening demo until the Terminal window is closed.
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ ! -f artifacts/audition/index.json ]]; then
  .trainenv/bin/python -m listening.library
fi
ip=$(.trainenv/bin/python -c 'from listening.serve import addresses; print(addresses()[0])')
if /usr/bin/curl --noproxy '*' --silent --fail --max-time 3 --head "http://$ip:8768/library.json" >/dev/null; then
  echo "Already running at http://$ip:8768/"
  exit 0
fi
exec .trainenv/bin/python -m listening.serve
