#!/bin/bash
# Keep the app checks in sync with the Xcode configuration without evaluating it as shell.
set -euo pipefail
cd "$(dirname "$0")/../.."
configs=(podcasts/Config/Base.xcconfig)
if [[ -f podcasts/Config/Local.xcconfig ]]; then
  configs+=(podcasts/Config/Local.xcconfig)
fi
bundle="$(awk '/^[[:space:]]*CUTLINE_BUNDLE_ID[[:space:]]*=/ {
  sub(/^[^=]*=[[:space:]]*/, ""); sub(/[[:space:]].*$/, ""); id = $0
} END {print id}' "${configs[@]}")"
if ! [[ "$bundle" =~ ^[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+)+$ ]]; then
  echo "Set CUTLINE_BUNDLE_ID in podcasts/Config/Local.xcconfig." >&2
  exit 1
fi
printf '%s\n' "$bundle"
