"""Verify integer traces and their exact float reductions in the measuring environment."""

import json
import subprocess
import sys
from pathlib import Path

from .common import read
from .profile import DEST, targets, verify

# The two NumPy versions on this Mac reduce means in different orders. Keep the
# original verifier (including exact equality) and run it where we sampled time.
PYTHON = Path("../lfm-audio-inference-lab/.venv/bin/python")


def local():
    return {name: verify(name) for name in targets()}


def verified():
    if (
        not PYTHON.exists()
        or Path(sys.prefix).resolve() == PYTHON.parent.parent.resolve()
    ):
        return local()
    raw = subprocess.check_output([str(PYTHON), "-B", "-m", "detection.depth.times"])
    data = json.loads(raw)
    assert list(data) == targets()
    for name, row in data.items():
        assert row == read(DEST / (name + ".json"))
    return data


if __name__ == "__main__":
    print(json.dumps(local(), allow_nan=False))
