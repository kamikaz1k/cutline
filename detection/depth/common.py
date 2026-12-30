"""Host filesystem, pinned training inputs, and numeric-only dashboard updates."""

import hashlib
import json
import time
from pathlib import Path

from matchbox.podcast_report import publish as send
from matchbox.podcast_report import write

__all__ = [
    "BASE",
    "CAD",
    "INDEX",
    "PREV",
    "REF",
    "ROOT",
    "SOURCE",
    "SPLIT_SHA",
    "TEACHERS",
    "publish",
    "read",
    "sha",
    "write",
]

ROOT = Path("artifacts/detection/depth")
CAD = ROOT.parent / "cadence20"
PREV = ROOT.parent / "student"
INDEX = ROOT / "teachers.json"
SOURCE = "8f0df50dcfbcded44f7639223683396ccee6187dcd277df6e01f4c753c465752"
TEACHERS = "0c09016819589c0373bcf1696d389bb44cd5b0261fa3121592dc0a0e74de373b"
SPLIT_SHA = "29751e74f9c4549764e2f9bdf7524ad1e838f1889091427f4c7547e98ba0eee8"
BASE = "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5"
REF = "b6f7452f0c20fdd5074bc1bf30a3c0a1abea33efb7c35a61a64ee4fbf9b4bd47"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def publish(**values):
    assert all(type(v) in (int, float) for v in values.values())
    send(
        {
            "evaluation": {
                "depth_" + k: v for k, v in dict(values, updated=time.time()).items()
            }
        },
        merge="evaluation",
    )
