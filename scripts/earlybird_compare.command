#!/bin/sh
# This page only plays the saved podcast mix. No uploads or model processes.
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ip=$(.trainenv/bin/python -B -c 'from listening.serve import addresses; print(addresses()[0])')
if /usr/bin/curl --noproxy '*' --silent --fail --max-time 3 --head "http://$ip:8769/" | grep -iq "server: Cutline"; then
  echo "Already running at http://$ip:8769/"
  exit 0
fi
.trainenv/bin/python -B -m detection.bird_player
exec .trainenv/bin/python -B -m listening.serve --comparison
