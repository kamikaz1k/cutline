#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
out=artifacts/podcasts/checks
mkdir -p "$out" artifacts/podcasts/swiftcache
compile=(nice -n 12 xcrun swiftc -j 1 -swift-version 5 -module-cache-path artifacts/podcasts/swiftcache)
sources=(podcasts/App/{Models,FeedReader,Directory}.swift)
"${compile[@]}" "${sources[@]}" podcasts/Tests/DirectoryChecks.swift -o "$out/directory"
"$out/directory" "$@"
"${compile[@]}" "${sources[@]}" podcasts/App/Library.swift podcasts/Tests/LibraryChecks.swift -o "$out/library"
"$out/library"
if [[ " $* " == *" --streams "* ]]; then
    nice -n 14 python3 podcasts/Tests/check-streams.py
    nice -n 14 python3 podcasts/Tests/check-streams.py --long
fi
engine=(apple/Shared/Detector.swift podcasts/App/{Models,SpeechScan,EpisodeStream,EpisodeFilter,WordCheck,RangedAudio,LiveSpeech,Nemo*}.swift)
"${compile[@]}" "${engine[@]}" podcasts/Tests/FilterPreferencesChecks.swift -o "$out/filter-preferences"
"$out/filter-preferences"
if [[ " $* " == *" --player "* ]]; then
    paired=artifacts/podcasts/paired
    test -s "$paired/NemoStream.bin"
    test -s "$paired/NemoStream.json"
    "${compile[@]}" -O -whole-module-optimization -D STREAM_CHECK "${engine[@]}" \
        podcasts/App/FullEpisodeCheck.swift podcasts/Tests/FullPlayerCheck.swift -o "$paired/FullPlayerCheck"
    nice -n 18 "$paired/FullPlayerCheck" podcasts/App/Resources/PodcastMix.wav switch
    args=(--player)
    if [[ " $* " == *" --long "* ]]; then args+=(--long); fi
    nice -n 18 python3 podcasts/Tests/check-streams.py "${args[@]}"
fi
if [[ " $* " == *" --playback "* || " $* " == *" --human "* ]]; then
    dest="$out/analysis"
    mkdir -p "$dest"
    cp podcasts/App/Resources/MFCC.bin "$dest/"
    for model in Redactor Phonetic; do
        nice -n 14 xcrun coremlcompiler compile "podcasts/App/Resources/$model.mlpackage" "$dest"
    done
    "${compile[@]}" -O -whole-module-optimization -D STREAM_CHECK "${engine[@]}" podcasts/Tests/EpisodeCheck.swift -o "$dest/EpisodeCheck"
    if [[ " $* " == *" --playback "* ]]; then
        nice -n 16 "$dest/EpisodeCheck"
        "${compile[@]}" -O -whole-module-optimization "${engine[@]}" podcasts/App/AudioWindow.swift podcasts/Tests/SpeechCheck.swift -o "$dest/SpeechCheck"
        nice -n 16 "$dest/SpeechCheck"
        nice -n 16 python3 podcasts/Tests/check-streams.py --playback
        if [[ " $* " == *" --long "* ]]; then
            nice -n 16 python3 podcasts/Tests/check-streams.py --playback --long
        fi
    fi
    if [[ " $* " == *" --human "* ]]; then
        nice -n 19 python3 podcasts/Tests/check-podcasts.py
    fi
fi
if [[ " $* " == *" --ui "* ]]; then
    : "${CUTLINE_SIMULATOR:?Set CUTLINE_SIMULATOR to the intended iPhone simulator UUID}"
    include="${CUTLINE_INCLUDE_SAMPLES:-NO}"
    case "$include" in
        YES|NO) ;;
        *) echo "Set CUTLINE_INCLUDE_SAMPLES to YES or NO." >&2; exit 2 ;;
    esac
    ui_cases=()
    if [[ -e podcasts/App/Resources/PodcastMix.wav || -e podcasts/App/Resources/PodcastSources.txt || "$include" = YES ]]; then
        "${CUTLINE_PYTHON:-python3}" -B podcasts/Scripts/prepare-sample.py
    fi
    if [[ "$include" = NO && ( ! -f podcasts/App/Resources/PodcastMix.wav || ! -f podcasts/App/Resources/MFCC.bin ) ]]; then
        echo "Running the public UI checks. Playback tests require the optional recordings and compact models on simulator."
        for test in testSettingsAndConnections testSmartLinks testSpotifyShareSheet testSearchConnectionShortcut testNoAccountAndInvalidLink testDetectorGuideSettings; do
            ui_cases+=("-only-testing:PodsUITests/PodsUITests/$test")
        done
    fi
    podcasts/Scripts/prepare-sdk.sh
    nice -n 12 xcodebuild -project podcasts/CutlinePods.xcodeproj -scheme CutlinePods \
        -configuration Debug -destination "platform=iOS Simulator,id=$CUTLINE_SIMULATOR" \
        -derivedDataPath artifacts/podcasts/sim -jobs 2 -parallel-testing-enabled NO \
        -maximum-concurrent-test-simulator-destinations 1 CUTLINE_INCLUDE_SAMPLES="$include" ${ui_cases[@]+"${ui_cases[@]}"} test
fi
