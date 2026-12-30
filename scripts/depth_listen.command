#!/bin/sh
# Private playback only. Uses the same peer restriction as the other Cutline demos.
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=.:.phonemeenv HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
page=artifacts/detection/depth/listen.html
if ! test -r "$page"; then
    printf '%s\n' 'Build the comparison first. See docs/DEPTH_REPLAY.md.'
    exit 1
fi
host=$(.trainenv/bin/python -B -c 'from listening.serve import addresses; print(addresses()[0])')
url=http://$host:8774/
if /usr/bin/curl --noproxy '*' --silent --fail --head --max-time 3 "$url" >/dev/null; then
    if /usr/bin/curl --noproxy '*' --silent --fail --max-time 6 --max-filesize 2500000 "$url" | /usr/bin/cmp -s "$page" -; then
        printf 'The current comparison is already available at %s#500\n' "$url"
        exit 0
    fi
    printf '%s\n' 'A different page is already using port 8774.'
    exit 1
fi
printf '%s\n' 'Keep Tailscale running on the Mac and iPhone. Press Control-C to stop the comparison.'
exec .trainenv/bin/python -B -u -m detection.depth.listen serve --port 8774
