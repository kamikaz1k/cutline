"""Files needed by the offline streaming detector. Does not import any dataset code."""

import hashlib
import json
from pathlib import Path

WEIGHTS = Path("models/detection/earlybird-pilot")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
