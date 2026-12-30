#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python="${CUTLINE_PYTHON:-python3}"
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
    echo "Use Python 3.9 or later. Set CUTLINE_PYTHON to its executable if needed." >&2
    exit 2
fi
exec "$python" -B podcasts/Scripts/public_models.py "$@"
