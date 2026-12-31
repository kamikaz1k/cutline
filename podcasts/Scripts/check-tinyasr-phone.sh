#!/bin/bash
# Runs the listener build's silent on-device checks. No research archive needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
device="${CUTLINE_DEVICE_ID:-}"
if [[ -z "$device" && -f podcasts/Config/Device.local ]]; then
  device="$(<podcasts/Config/Device.local)"
fi
[[ -n "$device" ]] || { echo "Set CUTLINE_DEVICE_ID to the paired iPhone." >&2; exit 1; }
bundle="$(bash podcasts/Scripts/bundle-id.sh)"
out=artifacts/podcasts/checks
mkdir -p "$out"
id="$(uuidgen | tr '[:lower:]' '[:upper:]')"
name="CutlinePlayer-$id.json"
mode="${1:---check}"
case "$mode" in
  --check) args=(-checkPodcastPlayer "$id") ;;
  --apply-default) args=(-applyPodcastDefault -checkPodcastPlayer "$id") ;;
  --settings) args=(-readPodcastDefault "$id"); name="CutlineSettings-$id.json" ;;
  *) echo "Expected --check, --apply-default or --settings" >&2; exit 2 ;;
esac
echo "Starting Cutline Pods ($mode). Keep the phone unlocked and the app visible."
xcrun devicectl device process launch --device "$device" --timeout 20 --terminate-existing \
  "$bundle" -- "${args[@]}"
for ((attempt=0; attempt<45; attempt++)); do
  sleep 2
  if xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
      --domain-identifier "$bundle" --timeout 8 --source "tmp/$name" --destination "$out/$name" \
      > "$out/$id-copy.log" 2>&1 && [[ -s "$out/$name" ]]; then
    if [[ "$mode" == "--settings" ]]; then
      python3 -m json.tool "$out/$name"
      cp "$out/$name" "$out/latest-listener-settings.json"
    else
      python3 -B podcasts/Tests/report-tinyasr.py "$out/$name"
      cp "$out/$name" "$out/latest-tinyasr.json"
    fi
    exit 0
  fi
done
echo "The app did not return its report. Check that the phone is unlocked and Cutline Pods is in front." >&2
exit 1
