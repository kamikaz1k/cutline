#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
PROJECT_DIR=${SCRIPT_DIR:h}
MODEL_NAME=sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20
MODEL_DIR="$PROJECT_DIR/models/$MODEL_NAME"
ARCHIVE=/tmp/$MODEL_NAME.tar.bz2

cd "$PROJECT_DIR"
UV_CACHE_DIR=/tmp/realtime-censor-uv-cache uv venv --python 3.12 .venv
UV_CACHE_DIR=/tmp/realtime-censor-uv-cache uv sync

# sherpa-onnx 1.13.7's macOS wheel looks for an unversioned ONNX Runtime
# dylib beside its extension. Repair that packaging mismatch locally.
ORT_DIR="$PROJECT_DIR/.venv/lib/python3.12/site-packages/onnxruntime/capi"
SHERPA_LIB="$PROJECT_DIR/.venv/lib/python3.12/site-packages/sherpa_onnx/lib"
ORT_DYLIB=$(find "$ORT_DIR" -name 'libonnxruntime.*.dylib' -print -quit)
ln -sf "../../onnxruntime/capi/${ORT_DYLIB:t}" "$SHERPA_LIB/libonnxruntime.dylib"

if [[ ! -d "$MODEL_DIR" ]]; then
  mkdir -p "$PROJECT_DIR/models"
  curl -L --fail --output "$ARCHIVE" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$MODEL_NAME.tar.bz2"
  tar -xjf "$ARCHIVE" -C "$PROJECT_DIR/models"
fi

"$PROJECT_DIR/.venv/bin/sherpa-onnx-cli" text2token \
  --tokens "$MODEL_DIR/tokens.txt" \
  --tokens-type phone+ppinyin \
  --lexicon "$MODEL_DIR/en.phone" \
  "$PROJECT_DIR/keywords_raw.txt" \
  "$PROJECT_DIR/keywords.txt"

echo "Ready. Run scripts/smoke_test_macos.sh"

