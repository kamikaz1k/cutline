#!/bin/sh
# Recreate one full fine-tune without overwriting an existing checkpoint.
set -eu
cd "$(dirname "$0")/.."
base=artifacts/matchbox
case "${1:-}" in
    mixed|human|voices|short|field|phonetic|leveled|mined|reviewed) name=$1 ;;
    *) printf '%s\n' "Usage: scripts/train_matchbox.sh {mixed|human|voices|short|field|phonetic|leveled|mined|reviewed} [new-checkpoint.pt]" >&2; exit 2 ;;
esac
output=${2:-models/matchbox/$name.pt}
if [ -e "$output" ] || [ -e "${output%.*}.json" ]; then
    echo "Choose an unused output path. The second argument can override the filename." >&2
    exit 1
fi
set -- --device "${DEVICE:-mps}" --epochs 24 --output "$output" --augment 1 \
    --data "$base/kokoro" "$base/libri"
case "$name" in
    mixed) set -- "$@" --right 30 --batch 48 --threads 2 --train-per-voice 60 --dev-per-voice 24 ;;
    human) set -- "$@" "$base/cv-adapt" --right 24 --batch 64 --threads 3 --real-copies 6 --train-per-voice 120 ;;
    *)
        set -- "$@" "$base/cv-adapt" "$base/collected" "$base/voice-training"
        if [ "$name" != voices ] && [ "$name" != short ]; then
            set -- "$@" "$base/interviews"
            if [ "$name" = mined ]; then
                test -s "$base/mined/counts.json" || { echo "Run python -m matchbox.mine first." >&2; exit 1; }
                set -- "$@" "$base/mined"
            elif [ "$name" = reviewed ]; then
                reviewed=${REVIEWED_DIR:-$base/reviewed}
                test -d "$reviewed/train" || { echo "Prepare reviewed training clips first." >&2; exit 1; }
                set -- "$@" "$reviewed"
            fi
            set -- "$@" --interview-copies 3
        fi
        right=24
        if [ "$name" = short ]; then right=10; fi
        set -- "$@" --batch 64 --threads 3 --real-copies 6 --context-copies 14 --voice-copies 3 --right "$right"
        if [ "$name" = leveled ]; then set -- "$@" --agc; fi
        if [ "$name" != voices ] && [ "$name" != short ] && [ "$name" != field ]; then
            for subset in cv-adapt kokoro voice-training libri; do
                test -f "$base/$subset/characters.npz" || { echo "Run scripts/prepare_matchbox.sh teacher first." >&2; exit 1; }
            done
            set -- "$@" --teacher .12
        fi
        ;;
esac
exec .trainenv/bin/python -m matchbox.train "$@"
