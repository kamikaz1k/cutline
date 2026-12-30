#!/bin/bash
# Rerun only the paired measurements. Development and test sets stay separate.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
p=artifacts/podcasts/paired
py="${CUTLINE_MLX_PYTHON:-../lfm-audio-inference-lab/.venv/bin/python}"
mkdir -p "$p" artifacts/podcasts/swiftcache
swift=(nice -n 14 xcrun swiftc -swift-version 5 -O -j 1 -whole-module-optimization -module-cache-path artifacts/podcasts/swiftcache)
common=(podcasts/App/{Models,LiveSpeech,PairedPCM}.swift)
case "${1:---verify}" in
    --record)
        python3 podcasts/Scripts/prepare-comparison.py
        "${swift[@]}" -D PAIR_CLI "${common[@]}" podcasts/Tests/StreamSpeech.swift -o "$p/StreamSpeech"
        run="$p/$(date -u +%Y%m%d-%H%M%S)"
        mkdir "$run"
        echo "Saving the new paired run to $run"
        for name in mix test; do
            wav="$p/test.wav"
            if [[ $name == mix ]]; then wav=podcasts/App/Resources/PodcastMix.wav; fi
            caffeinate -i nice -n 10 "$py" podcasts/Scripts/stream-nemotron.py "$wav" "$run/$name-nemotron.json" >"$run/$name-nemotron.log" 2>&1 &
            pid=$!
            if ! caffeinate -i nice -n 10 "$p/StreamSpeech" "$wav" "$run/$name-apple.json" >"$run/$name-apple.log" 2>&1; then
                wait "$pid" || true
                tail -15 "$run/$name-apple.log"
                exit 1
            fi
            wait "$pid"
            python3 podcasts/Scripts/score-comparison.py --directory "$run" "$name"
        done
        echo "Saved separately. The current iPhone benchmark is unchanged."
        ;;
    --pack)
        nice -n 14 "$py" podcasts/Scripts/pack-nemotron.py
        ;;
    --verify)
        python3 podcasts/Scripts/score-comparison.py mix test
        "${swift[@]}" "${common[@]}" podcasts/App/PairedComparison.swift podcasts/Tests/PairChecks.swift -o "$p/PairChecks"
        nice -n 14 "$p/PairChecks" mix test
        ;;
    --episode)
        "${swift[@]}" -D STREAM_CHECK "${common[@]}" podcasts/App/Nemo*.swift podcasts/App/{AudioWindow,RangedAudio,PairedComparison,PhoneComparison,LabArchive}.swift podcasts/Tests/PairedEpisodeCheck.swift -o "$p/PairedEpisodeCheck"
        nice -n 14 python3 podcasts/Tests/check-streams.py --paired
        ;;
    --native)
        "${swift[@]}" -D NEMO_CHECK "${common[@]}" podcasts/App/Nemo*.swift podcasts/Tests/NemoCheck.swift -o "$p/NemoCheck"
        wav=podcasts/App/Resources/PodcastMix.wav
        nice -n 14 "$p/NemoCheck" "$wav" 637 80
        nice -n 14 "$py" podcasts/Tests/check-native.py "$wav" 637
        ;;
    *) echo "Options include --record, --verify, --native, --episode and --pack." >&2; exit 1 ;;
esac
