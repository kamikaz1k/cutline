#!/bin/sh
# Open a read-only listening session until the Terminal window closes.
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=.:.phonemeenv HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
page=artifacts/detection/student/phone-listening.html
if ! test -r "$page"; then
    printf '%s\n' 'Build the blind playlist first. See docs/PHONE_REPLAY.md.'
    exit 1
fi
ip=$(.trainenv/bin/python -B -c 'from listening.serve import addresses; print(addresses()[0])')
url=http://$ip:8773/
if /usr/bin/curl --noproxy '*' --silent --fail --head --max-time 3 "$url" >/dev/null; then
    if /usr/bin/curl --noproxy '*' --silent --fail --max-time 6 --max-filesize 5000000 "$url" | /usr/bin/cmp -s "$page" -; then
        printf 'The current listening test is already open at %s#500\n' "$url"
        exit 0
    fi
    printf '%s\n' 'Port 8773 is serving a different page. Close the older listening session before launching a new one.'
    exit 1
fi
printf '%s\n' 'Keep Tailscale running on this Mac and your iPhone. Press Control-C to stop listening.'
exec .trainenv/bin/python -B -u -m detection.student.listen serve --port 8773
