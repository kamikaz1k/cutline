"""Cache the two public Open Yap conversation shards and their attribution locally."""

import hashlib
import json
import subprocess
from pathlib import Path

FOLDER = Path("artifacts/detection/student/fresh/open-yap")
REVISION = "b4b4a69af6ede56b387487bfc1404216e21a1748"
URL = "https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k/resolve/" + REVISION
FILES = ("shard-00000.tar", "shard-00001.tar")
SUMS = ("3e9da0c3d050bcd82527e75da7bddd39f16a236824a56b4ea96a55e6464f9dc0",
        "436d7661ddf39a93a9680d9c5487aa1cf99146d4cd593bb49993fded1d1b2dcf")


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(name, check=None):
    path = FOLDER / name
    partial = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "15", "--retry", "3", "--max-time", "600",
                        "--continue-at", "-", "--output", str(partial), URL + "/" + name],
                       check=True)
        if check:
            assert checksum(partial) == check["sha256"]
        partial.replace(path)
    if check:
        assert path.stat().st_size == check["byteLength"] and checksum(path) == check["sha256"]
    print("Verified", name, path.stat().st_size, flush=True)


def fetch():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "LICENSE.txt", "verification.json"):
        download(name)
    checks = json.loads((FOLDER / "verification.json").read_bytes())["files"]
    assert tuple(checks[k]["sha256"] for k in FILES) == SUMS
    for name in ("metadata.jsonl", *FILES):
        download(name, checks[name])


if __name__ == "__main__":
    fetch()
