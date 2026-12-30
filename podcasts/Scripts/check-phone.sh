#!/bin/bash
# Run the opt-in, silent fixture check on the paired development phone.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
device="${1:?Pass the CoreDevice identifier of the paired iPhone.}"
bundle="$(bash podcasts/Scripts/bundle-id.sh)"
check="$(uuidgen | tr '[:lower:]' '[:upper:]')"
out=artifacts/podcasts/checks
mkdir -p "$out"
name="Cutline-$check.json"
echo "Launching the silent sample check."
if ! xcrun devicectl device process launch --device "$device" --timeout 20 "$bundle" -- -checkCutlineMix "$check"; then
    echo "The development build is installed. Check the launch error above and retry with the device unlocked."
    exit 1
fi
# Read only the unique report this launch writes in the app's temporary folder.
for attempt in {1..18}; do
    sleep 2
    if xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
        --domain-identifier "$bundle" --timeout 9 --source "tmp/$name" --destination "$out/$name" \
        > "$out/latest-check-copy.log" 2>&1 && [[ -s "$out/$name" ]]; then
        python3 podcasts/Tests/report-phone.py "$out/$name"
        cp "$out/$name" "$out/latest-phone.json"
        exit 0
    fi
done
echo "The app installed but the device did not return the test report."
tail -5 "$out/latest-check-copy.log"
exit 1
