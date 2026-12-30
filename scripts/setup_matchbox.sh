#!/bin/sh
# Isolated from the older sherpa-onnx .venv. Pinned Apple Silicon development stack.
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .trainenv/bin/python ]; then uv venv --python 3.11 .trainenv; fi
uv pip install --python .trainenv/bin/python -r matchbox/requirements.txt
mkdir -p models/training models/matchbox artifacts/matchbox/public
fetch() {
    target=$1
    url=$2
    hash=$3
    valid() {
        [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$hash" ]
    }
    if ! valid "$target"; then
        curl -fsSL --retry 3 --max-time 1800 -o "$target.partial" "$url"
        valid "$target.partial" || { echo "Checksum failed for $target" >&2; exit 1; }
        mv "$target.partial" "$target"
    fi
}
assets=models/training
speech=artifacts/matchbox/public
kokoro=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1
weights=commandrecognition_en_matchboxnet3x1x64_v2
fetch "$assets/matchbox.nemo" "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/$weights/versions/1.0.0rc1/files/$weights.nemo" 0697bff0f8b7cb77052a2c2204680b1f948c646664406a4121944880d0a54286
fetch "$assets/kokoro-v1.0.int8.onnx" "$kokoro/kokoro-v1.0.int8.onnx" ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c
fetch "$assets/voices-v1.0.bin" "$kokoro/voices-v1.0.bin" bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
if [ "${1:-}" = "--speech" ]; then
    wav=wav2vec2_fairseq_base_ls960_asr_ls960.pth
    fetch "$assets/$wav" "https://download.pytorch.org/torchaudio/models/$wav" 488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d
    corpus=https://huggingface.co/datasets/Lameus/en_spontaneous_profanity/resolve/aff9ae68d9d3f2505e71cd4bdf4e14b8a8ead197
    fetch "$speech/cleaned_cv.zip" "$corpus/cleaned_cv.zip" d39fa559569f333c6d2b0d053e84e81ba7ef12845c8553c81380c9b46640f48b
    fetch "$speech/cv_corpus_cleaned_annot.csv" "$corpus/cv_corpus_cleaned_annot.csv" 21397fa6372caaf69efa63d2865e7cfbf12e6b941da57c165da301f422cc768b
    fetch "$speech/collected_records.zip" "$corpus/collected_records.zip" fa1dc175b30f2a1b8322f77a660084b7fc02772eec3dd924a8201920592b9e13
    fetch "$speech/records_annotation.json" "$corpus/records_annotation.json" 2259541b84d099c5bfb487cf0124ce908de0f1fe8bd632b63adda197ab20bb6a
    libri=https://www.openslr.org/resources/12
    fetch "$speech/dev-clean.tar.gz" "$libri/dev-clean.tar.gz" 76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3
    fetch "$speech/test-clean.tar.gz" "$libri/test-clean.tar.gz" 39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23
fi
