#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=artifacts/podcasts/SDK
sdk="$src/ios-sdk-5.0.1/SpotifyiOS.xcframework"
archive="$src/ios-sdk-v5.0.1.zip"
sha=0a33b716c124de3b5c195fd35c3d34940a6ef9d57918fd68e8f3c567a88c0063
mkdir -p "$src"
if [ ! -f "$archive" ]; then
  curl -fsSL --retry 2 --max-time 90 'https://codeload.github.com/spotify/ios-sdk/zip/refs/tags/v5.0.1' -o "$archive.part"
  echo "$sha  $archive.part" | shasum -a 256 -c -
  mv "$archive.part" "$archive"
fi
echo "$sha  $archive" | shasum -a 256 -c -
if [ ! -f "$sdk/ios-arm64/SpotifyiOS.framework/SpotifyiOS" ] || [ ! -f "$sdk/ios-arm64_x86_64-simulator/SpotifyiOS.framework/SpotifyiOS" ]; then
  unzip -q -o "$archive" 'ios-sdk-5.0.1/SpotifyiOS.xcframework/*' -d "$src"
fi
