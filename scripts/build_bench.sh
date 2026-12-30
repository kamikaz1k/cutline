#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
mkdir -p artifacts/matchbox
xcrun swiftc -O -module-cache-path "${TMPDIR:-/tmp}/censor-modules" -target arm64-apple-macosx14.4 \
  apple/Shared/Detector.swift apple/CLI/Benchmark.swift -o artifacts/matchbox/censor-bench
xcrun swiftc -O -module-cache-path "${TMPDIR:-/tmp}/censor-modules" -target arm64-apple-macosx14.4 \
  apple/Shared/*.swift apple/CLI/Render.swift -o artifacts/matchbox/censor-render
xcrun swiftc -O -module-cache-path "${TMPDIR:-/tmp}/censor-modules" -target arm64-apple-macosx14.4 \
  apple/Shared/Detector.swift apple/CLI/Stream.swift -o artifacts/matchbox/censor-stream
