#!/bin/sh
# Run from the repository with the datasets prepared. Each checkpoint is new.
set -eu
cd "$(dirname "$0")/.."
base=artifacts/matchbox
work=$base/naturalvoices
variant=${1:?Choose pilot, first, control, warm, full, context, refine, or timing}
run=nv-$variant
if [ "$#" -gt 2 ]; then
    echo "Usage: $0 VARIANT [new-run-label]" >&2
    exit 2
fi
if [ -n "${2:-}" ]; then
    case "$2" in
        *[!a-z0-9-]*|-*) echo "Choose a lowercase run label with letters, digits and hyphens." >&2; exit 2 ;;
    esac
    run=$run-$2
fi
if [ "${#run}" -gt 43 ]; then echo "Choose a shorter run label." >&2; exit 2; fi
out=models/matchbox/$run.pt
progress=$work/progress/$run.json
if [ -n "${PREPARE_FEATURES:-}" ]; then
    if [ -n "${PREPARED_FEATURES:-}" ]; then
        echo "Choose either preparation or reuse." >&2
        exit 2
    fi
    DEVICE=cpu
    progress=$work/preparing-$run.json
fi
if [ -f "$out" ] || [ -f "${out%.*}.json" ]; then
    echo "Results already exist. Add a new run label, for example $0 $variant repeat-2." >&2
    exit 1
fi
if [ "$variant" = pilot ]; then
    tag=podcast-pilot
    .trainenv/bin/python -m scripts.nv_pilot
elif [ "$variant" = first ]; then
    tag=podcast-first
    test -s "$base/$tag/characters.sha256"
else
    tag=podcast
    test -s "$base/$tag/audit.json"
    if [ "$variant" != control ]; then test -s "$base/$tag/characters.sha256"; fi
fi
set -- --data "$base/kokoro" "$base/libri" "$base/cv-adapt" "$base/collected" \
    "$base/voice-training" "$base/interviews" "$base/$tag" --device "${DEVICE:-mps}" \
    --batch 64 --teacher .12 --compact --output "$out" --progress "$progress"
if [ "$variant" != "pilot" ]; then
    set -- "$@" --feature-cache "$work/cache"
    if [ "${DEVICE:-mps}" = mps ]; then set -- "$@" --gpu-limit-mib 3072; fi
fi
case "$variant" in
    pilot)
        set -- "$@" --resume-weights models/matchbox/detector.pt --epochs 10 --threads 2 \
            --right 24 --lr-scale .19 --focus .85 --podcast-copies 1 --interview-copies 1 \
            --real-copies 3 --voice-copies 2 --context-copies 5 ;;
    first)
        set -- "$@" --resume-weights models/matchbox/detector.pt --right 24 --epochs 10 --threads 2 \
             --lr-scale .19 --focus .85 --podcast-copies 1 --interview-copies 1 \
             --real-copies 3 --voice-copies 2 --context-copies 5 ;;
    control|warm|full|context|refine|timing)
        set -- "$@" --threads 3 --interview-copies 3 --real-copies 6 --voice-copies 3 \
            --context-copies 14 --augment 1
        case "$variant" in
            control) set -- "$@" --right 24 --epochs 24 --skip-podcast-teacher ;;
            warm) set -- "$@" --resume-weights models/matchbox/detector.pt --right 24 \
                --epochs 12 --lr-scale .24 --focus .85 --podcast-copies 1 ;;
            full) set -- "$@" --right 24 --epochs 24 ;;
            refine|timing)
                set -- "$@" --resume-weights "${FULL_CHECKPOINT:-models/matchbox/nv-full.pt}" --right 24 \
                    --epochs 12 --lr-scale .16 --focus .85 --podcast-copies 1
                if [ "$variant" = timing ]; then set -- "$@" --gate-loss .10; fi ;;
            context) set -- "$@" --right 30 --epochs 24 --focus .85 --podcast-copies 1 ;;
        esac ;;
    *) echo "Unknown model variant." >&2; exit 2 ;;
esac
if [ -n "${PREPARE_FEATURES:-}" ]; then set -- "$@" --prepare "$PREPARE_FEATURES"; fi
if [ -n "${PREPARED_FEATURES:-}" ]; then set -- "$@" --prepared "$PREPARED_FEATURES"; fi
if [ "${DEVICE:-mps}" = mps ] && [ "${PIPELINE_BATCHES:-1}" = 1 ]; then
    set -- "$@" --pipeline
fi
exec .trainenv/bin/python -m matchbox.train "$@"
