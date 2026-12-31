#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
include="${CUTLINE_INCLUDE_SAMPLES:-NO}"
case "$include" in
    YES|NO) ;;
    *) echo "Set CUTLINE_INCLUDE_SAMPLES to YES or NO." >&2; exit 2 ;;
esac
podcasts/Scripts/prepare-models.sh --check
podcasts/Scripts/prepare-sdk.sh
root=artifacts/podcasts
mkdir -p "$root/checks"
resources=podcasts/App/Resources
tiny=NO
if [[ -f "$root/tinyasr/iphoneos/module.modulemap" || -f "$resources/TinyASR.tzf" || "${CUTLINE_TINYASR:-NO}" == YES ]]; then
  python3 -B podcasts/Scripts/prepare-tinyasr.py
  tiny=YES
fi
sample="$root/Cutline-Podcast-Sample.zip"
python="${CUTLINE_PYTHON:-python3}"
if [[ -s "$sample" && ( ! -f "$resources/PodcastMix.wav" || ! -f "$resources/PodcastSources.txt" ) ]]; then
  "$python" -B podcasts/Scripts/prepare-sample.py --restore "$sample"
fi
mix=NO
if [[ -e "$resources/PodcastMix.wav" || -e "$resources/PodcastSources.txt" || "$include" = YES ]]; then
  "$python" -B podcasts/Scripts/prepare-sample.py
  mix=YES
else
  echo "No podcast sample available. To include it, supply $sample as described in podcasts/README.md." >&2
fi
nice -n 12 xcodebuild -project podcasts/CutlinePods.xcodeproj -scheme CutlinePods \
  -configuration Release -destination 'generic/platform=iOS' -jobs "${CUTLINE_BUILD_JOBS:-2}" \
  -derivedDataPath "$root/device" SWIFT_COMPILATION_MODE=incremental CUTLINE_INCLUDE_SAMPLES="$include" build
app="$root/device/Build/Products/Release-iphoneos/CutlinePods.app"
test -f "$app/embedded.mobileprovision"
test -f "$app/Frameworks/SpotifyiOS.framework/SpotifyiOS"
for file in TinyASR.tzf TinyVAD.onnx; do
  if [[ "$tiny" = YES ]]; then
    cmp "$resources/$file" "$app/$file"
    test -s "$app/TinyASR-License.txt"
    test -s "$app/Silero-License.txt"
  elif [[ -e "$app/$file" ]]; then
    echo "Unexpected TinyASR file from an earlier build. Clean the build folder." >&2
    exit 1
  fi
done
for file in Redactor.mlmodelc Phonetic.mlmodelc MFCC.bin; do
  if [[ -f "$resources/MFCC.bin" ]]; then
    test -e "$app/$file" || { echo "Missing local detector resource $file" >&2; exit 1; }
  elif [[ -e "$app/$file" ]]; then
    echo "Unexpected detector resource $file from an earlier build. Clean the build folder." >&2
    exit 1
  fi
done
for file in DetectorGuide.json NemoStream.bin NemoStream.json NemoRapid.bin NemoRapid.json Notice.txt NVIDIA-License.txt ResearchCredits.txt SpotifyNotices.txt; do
  test -s "$app/$file" || { echo "App is missing $file" >&2; exit 1; }
done
if [[ "$mix" = YES ]]; then
  "$python" -B podcasts/Scripts/prepare-sample.py --folder "$app"
elif [[ -e "$app/PodcastMix.wav" || -e "$app/PodcastSources.txt" ]]; then
  echo "Unexpected podcast sample from an older build." >&2
  exit 1
fi
for file in Example.wav ComparisonTest.wav ComparisonTest.json ComparisonMix.json TunedReplay.json; do
  if [[ "$include" = YES ]]; then
    test -s "$app/$file" || { echo "Research build needs $file. See podcasts/README.md." >&2; exit 1; }
  elif [[ -e "$app/$file" ]]; then
    echo "Listener build unexpectedly contains $file. Check the Release exclusions." >&2
    exit 1
  fi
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
