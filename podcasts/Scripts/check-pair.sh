#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
device="${1:?Pass the CoreDevice identifier of the paired iPhone.}"
bundle="$(bash podcasts/Scripts/bundle-id.sh)"
check="$(uuidgen | tr '[:lower:]' '[:upper:]')"
out=artifacts/podcasts/checks
mkdir -p "$out"
name="CutlinePair-$check.json"
extra=()
grade=()
tries=26
if [[ "${2:-}" == --full ]]; then
    extra=(-checkFullTrack)
    grade=(--full)
    tries=324
fi
xcrun devicectl device process launch --device "$device" --timeout 25 "$bundle" -- -checkDetectorPair "$check" ${extra[@]+"${extra[@]}"}
echo "Measuring both detectors on the bundled audio."
for ((attempt=0; attempt<tries; attempt++)); do
    sleep 4
    if xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --timeout 9 --source "tmp/$name" --destination "$out/$name" \
        > "$out/last-pair-copy.log" 2>&1 && [[ -s "$out/$name" ]]; then
        python3 podcasts/Tests/report-pair.py "$out/$name" ${grade[@]+"${grade[@]}"}
        cp "$out/$name" "$out/latest-pair.json"
        exit 0
    fi
done
echo "Could not retrieve the paired report."
tail -5 "$out/last-pair-copy.log"
exit 1
