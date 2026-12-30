#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
device="${1:?Pass the CoreDevice identifier of the paired iPhone.}"
bundle="$(bash podcasts/Scripts/bundle-id.sh)"
check="$(uuidgen | tr '[:lower:]' '[:upper:]')"
out=artifacts/podcasts/checks
mkdir -p "$out"
name="CutlinePlayer-$check.json"
xcrun devicectl device process launch --device "$device" --timeout 25 "$bundle" -- -checkFullPlayer "$check"
echo "Checking both Nemotron versions, Apple Speech and the silent player using the bundled audio."
for ((attempt=0; attempt<78; attempt++)); do
    sleep 4
    if xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --timeout 10 --source "tmp/$name" --destination "$out/$name" \
        > "$out/last-player-copy.log" 2>&1 && [[ -s "$out/$name" ]]; then
        python3 podcasts/Tests/report-player.py "$out/$name"
        cp "$out/$name" "$out/latest-player.json"
        exit 0
    fi
done
echo "Could not retrieve the full player report $name."
tail -5 "$out/last-player-copy.log"
exit 1
