#!/bin/bash
# Local release-path tests. No microphone, network podcast or training required.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
tiny=artifacts/podcasts/tinyasr/macosx
python3 -B podcasts/Scripts/prepare-tinyasr.py --platform macosx
python3 -B podcasts/Scripts/prepare-sample.py
sources=(apple/Shared/Detector.swift podcasts/App/{Models,SpeechScan,EpisodeStream,EpisodeFilter,WordCheck,RangedAudio,LiveSpeech,Nemo*,TinyASR,FullEpisodeCheck}.swift)
nice -n 15 xcrun swiftc -j 1 -swift-version 5 -module-cache-path artifacts/podcasts/swiftcache \
  -I "$tiny" -L "$tiny" -O -whole-module-optimization -D STREAM_CHECK \
  "${sources[@]}" podcasts/Tests/FullPlayerCheck.swift -o "$tiny/FullPlayerCheck"
for ms in 3000 2000; do
  nice -n 15 "$tiny/FullPlayerCheck" podcasts/App/Resources/PodcastMix.wav TinyASR "$ms" > "$tiny/mix-$ms.json"
  python3 -B podcasts/Tests/report-tinyasr.py "$tiny/mix-$ms.json"
done
if [[ " $* " == *" --seeks "* ]]; then
  nice -n 15 python3 -B podcasts/Tests/check-tinyasr-seeks.py
fi
if [[ " $* " == *" --streams "* ]]; then
  nice -n 15 python3 -B podcasts/Tests/check-streams.py --tinyasr
fi
if [[ " $* " == *" --long "* ]]; then
  nice -n 15 "$tiny/FullPlayerCheck" artifacts/podcasts/paired/test.wav TinyASR 3000 > "$tiny/long-3000.json"
  python3 -B podcasts/Tests/report-tinyasr.py "$tiny/long-3000.json" --long
fi
if [[ " $* " == *" --compare "* ]]; then
  # The command line harness looks for its signed-app equivalents beside
  # the executable. Use temporary links so the retained weights stay put.
  compare="$(mktemp -d "$tiny/comparison.XXXXXXXX")"
  trap 'rm -f "$compare"/{FullPlayerCheck,NemoStream.bin,NemoStream.json}; rmdir "$compare"' EXIT
  cp "$tiny/FullPlayerCheck" "$compare/"
  for file in NemoStream.bin NemoStream.json; do
    test -s "artifacts/podcasts/paired/$file"
    ln -s "$PWD/artifacts/podcasts/paired/$file" "$compare/$file"
  done
  for ms in 500 2000 3000; do
    name="$tiny/mix-nemotron-$ms.json"
    nice -n 15 "$compare/FullPlayerCheck" podcasts/App/Resources/PodcastMix.wav Nemotron "$ms" > "$name"
    python3 -B podcasts/Tests/report-tinyasr.py "$name" --nemotron-ms "$ms"
    if [[ " $* " == *" --long "* && "$ms" != 2000 ]]; then
      name="$tiny/long-nemotron-$ms.json"
      nice -n 15 "$compare/FullPlayerCheck" artifacts/podcasts/paired/test.wav Nemotron "$ms" > "$name"
      python3 -B podcasts/Tests/report-tinyasr.py "$name" --long --nemotron-ms "$ms"
    fi
  done
fi
