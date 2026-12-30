#!/bin/sh
# Run explicitly from the project. This command cannot train a model or contact Modal.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=.phonemeenv OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=../lfm-audio-inference-lab/.venv/bin/python
T=.trainenv/bin/python
mode=$1
shift
case "$mode" in
    dev|test) bits=4; split=$mode;;
    dev16) bits=16; split=dev;;
    test16) bits=16; split=test;;
    *) echo "Expected dev, test, dev16 or test16" >&2; exit 2;;
esac
if [ "$#" = 0 ]; then
    set -- d16-e08 d16-e12 d12-e08 d12-e12 d08-e08 d08-e12 d06-e08 d06-e12
fi
for tag in "$@"; do
    case "$tag" in
        d16-e08|d16-e12|d12-e08|d12-e12|d08-e08|d08-e12|d06-e08|d06-e12) ;;
        *) echo "Unexpected checkpoint identifier" >&2; exit 2;;
    esac
    if [ ! -f "artifacts/detection/depth/$tag.json" ]; then
        echo "Checkpoint $tag not available locally" >&2
        exit 1
    fi
    nice -n 12 "$M" -Bu -m detection.depth.predict "$split" "$tag" --bits "$bits" --rest 0.060 --limit 4096
    if [ "$split" = dev ]; then
        nice -n 12 "$T" -Bu -m detection.depth.calibrate "$tag" --bits "$bits"
    else
        nice -n 12 "$T" -Bu -m detection.depth.evaluate grade "$tag" --bits "$bits"
    fi
    if [ "$bits" = 4 ]; then
        nice -n 12 "$T" -Bu -m detection.depth.cards
    fi
done
