#!/bin/bash
# Prepare all three public iPhone detectors and the provider SDK. No signing or install.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
python="${CUTLINE_PYTHON:-python3}"
"$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3,9) else "Use Python 3.9 or later.")'
if ! command -v rustup >/dev/null || ! rustup target list --installed --toolchain stable | grep -qx aarch64-apple-ios; then
  echo 'Install stable Rust with rustup, then run rustup target add aarch64-apple-ios --toolchain stable.' >&2
  exit 1
fi
xcrun --sdk iphoneos --show-sdk-path >/dev/null
"$python" -B -m detection.tinyasr.prepare --packs en-ru-uk
"$python" -B podcasts/Scripts/prepare-tinyasr.py
podcasts/Scripts/prepare-models.sh --restore
podcasts/Scripts/prepare-sdk.sh
echo 'Ready to build Cutline Pods with TinyASR, Nemotron and Tuned 20 ms.'
