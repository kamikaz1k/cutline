#!/bin/bash
# Silent native Metal replay. Keep the research weights, score traces and labels unchanged.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export PYTHONPATH=.:.phonemeenv:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=artifacts/podcasts/checks
paired=artifacts/podcasts/paired
mkdir -p "$out" "$paired" artifacts/podcasts/swiftcache
python=.trainenv/bin/python
"$python" podcasts/Scripts/export-detector-guide.py --check
"$python" podcasts/Scripts/export-tuned-replay.py --check
compile=(nice -n 15 xcrun swiftc -swift-version 5 -O -j 1 -whole-module-optimization -module-cache-path artifacts/podcasts/swiftcache)
common=(podcasts/App/{Models,LiveSpeech,PairedPCM}.swift)
"${compile[@]}" "${common[@]}" podcasts/App/PairedComparison.swift podcasts/Tests/PairChecks.swift -o "$out/Pairs6"
nice -n 18 "$out/Pairs6" mix test
"${compile[@]}" "${common[@]}" podcasts/App/Nemo*.swift podcasts/Tests/RapidCheck.swift -o "$paired/RapidCheck"
nice -n 18 "$paired/RapidCheck" podcasts/App/Resources/PodcastMix.wav 24
engine=(apple/Shared/Detector.swift podcasts/App/{Models,SpeechScan,EpisodeStream,EpisodeFilter,WordCheck,RangedAudio,LiveSpeech,Nemo*,FullEpisodeCheck}.swift)
"${compile[@]}" -D STREAM_CHECK "${engine[@]}" podcasts/Tests/TunedPlayerCheck.swift -o "$paired/TunedPlayerCheck"
nice -n 18 "$paired/TunedPlayerCheck" podcasts/App/Resources/PodcastMix.wav
if [[ " $* " == *" --long "* ]]; then
    nice -n 19 "$paired/RapidCheck" podcasts/App/Resources/ComparisonTest.wav 55
fi
"$python" podcasts/Tests/check-tuned-player.py "$@"
