#!/bin/sh
# Start on demand. This changes no Tailscale settings and creates no background job.
set -eu
cd "$(dirname "$0")/.."
ts=$(command -v tailscale || true)
if [ -z "$ts" ]; then ts=/Applications/Tailscale.app/Contents/MacOS/Tailscale; fi
host=127.0.0.1
if [ -x "$ts" ]; then
    ip=$("$ts" ip -4 2>/dev/null | head -n 1)
    case "$ip" in
        100.*) host=$ip ;;
    esac
fi
if [ "$host" = 127.0.0.1 ]; then
    printf '%s\n' 'No Tailscale address available. This session will be Mac-only.'
fi
url=http://$host:8767/
printf 'Cutline monitor  %s\n' "$url"
if curl --noproxy '*' --silent --fail --max-time 3 "${url}status.json" | \
    .trainenv/bin/python -c 'import json,sys; d=json.load(sys.stdin); sys.exit(not {"runs","clips","teacher_total","parts","results"} <= d.keys())' 2>/dev/null
then
    printf '%s\n' 'The existing monitor is already serving this address.'
    exit 0
fi
printf '%s\n' 'Keep this window open while monitoring. Press Control-C to stop.'
exec .trainenv/bin/python -m scripts.nv_dashboard --host "$host" --port 8767
