#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
podcasts/Scripts/prepare-sdk.sh
root=artifacts/podcasts
mkdir -p "$root/checks"
nice -n 12 xcodebuild -project podcasts/CutlinePods.xcodeproj -scheme CutlinePods \
  -configuration Release -destination 'generic/platform=iOS' -jobs "${CUTLINE_BUILD_JOBS:-2}" \
  -derivedDataPath "$root/device" SWIFT_COMPILATION_MODE=incremental build
app="$root/device/Build/Products/Release-iphoneos/CutlinePods.app"
test -f "$app/embedded.mobileprovision"
test -f "$app/Frameworks/SpotifyiOS.framework/SpotifyiOS"
test -d "$app/Redactor.mlmodelc"
test -d "$app/Phonetic.mlmodelc"
test -f "$app/PodcastMix.wav"
for file in ComparisonTest.wav ComparisonTest.json ComparisonMix.json DetectorGuide.json TunedReplay.json NemoStream.bin NemoStream.json NemoRapid.bin NemoRapid.json Notice.txt NVIDIA-License.txt; do
  test -s "$app/$file"
done
codesign --verify --deep --strict --verbose=2 "$app"
stage="$(mktemp -d "$root/pack.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/Payload"
ditto "$app" "$stage/Payload/CutlinePods.app"
codesign --verify --deep --strict "$stage/Payload/CutlinePods.app"
ditto -c -k --keepParent --norsrc "$stage/Payload" "$stage/CutlinePods.ipa"
mv "$stage/CutlinePods.ipa" "$root/CutlinePods.ipa"
echo "Signed and verified $PWD/$root/CutlinePods.ipa"
