#!/bin/bash
# Rebuild and update Cutline Pods without removing the on-phone library.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
device="${CUTLINE_DEVICE_ID:-}"
if [[ -z "$device" && -f podcasts/Config/Device.local ]]; then
  device="$(<podcasts/Config/Device.local)"
fi
if [[ -z "$device" ]]; then
  echo "Set CUTLINE_DEVICE_ID to the paired iPhone's CoreDevice identifier." >&2
  exit 1
fi
bundle="$(bash podcasts/Scripts/bundle-id.sh)"
app="artifacts/podcasts/device/Build/Products/Release-iphoneos/CutlinePods.app"
echo "Checking the iPhone connection…"
if ! xcrun devicectl device info apps --device "$device" --bundle-id "$bundle" --timeout 20 >/dev/null; then
  echo "Unlock the paired iPhone and connect it by USB or to the same Wi-Fi network, then reopen Install.command." >&2
  exit 1
fi
if [[ "${CUTLINE_CHECK_PAIR:-0}" == 1 || "${CUTLINE_CHECK_MIX:-0}" == 1 ]]; then
  export CUTLINE_INCLUDE_SAMPLES=YES
fi
echo "Building Cutline Pods…"
mkdir -p artifacts/podcasts/checks
log=artifacts/podcasts/checks/install-build.log
if ! podcasts/Scripts/build-phone.sh >"$log" 2>&1; then
  tail -18 "$log"
  if grep -q 'errSecInternalComponent' "$log"; then
    echo "macOS denied development signing. Check the login keychain in Keychain Access and retry." >&2
  fi
  exit 1
fi
echo "Installing the signed app…"
xcrun devicectl device install app --device "$device" "$app" --timeout 480
installed="$(xcrun devicectl device info apps --device "$device" --bundle-id "$bundle" --timeout 20)"
echo "$installed"
if ! grep -Fq "$bundle" <<<"$installed"; then
  echo "Could not verify the app in the phone's installed-app list." >&2
  exit 1
fi
echo "Installed Cutline Pods."
if [[ "${CUTLINE_CHECK_PAIR:-0}" == 1 ]]; then
  bash podcasts/Scripts/check-pair.sh "$device"
elif [[ "${CUTLINE_CHECK_MIX:-0}" == 1 ]]; then
  bash podcasts/Scripts/check-phone.sh "$device"
elif ! xcrun devicectl device process launch --device "$device" "$bundle" --timeout 20; then
  echo "Unlock your phone and open Cutline Pods from the Home Screen."
fi
