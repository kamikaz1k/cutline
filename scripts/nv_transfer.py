"""Download pinned NaturalVoices speech archives in resumable byte ranges.

The importer verifies the complete SHA256 before accepting any clips. Keep
the original compressed ranges for reuse. Never unpack arbitrary member
paths, construct destinations only from the selected IDs.
"""

import argparse
import contextlib
import gzip
import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/resolve/cf8532b9fa1875eada6af5d76bd39c882c8ed90b"
BASE = Path("artifacts/matchbox/naturalvoices")
PARTS = [
    (10862731723, "1658e9f3a3b49a41fc02ad95d611fde6d5ddc9dea9051901f6ae8fe374d4f627"),
    (7099520518, "d0fce6939a940da1ed54140352d53db3ef5c65215e7773de4c5aca4d99cb6e5e"),
    (12473926811, "f8c0c755bcfd1468d5d979e5a279f68f71e8bac7502bb2fa12b37595738d60c7"),
    (12642302164, "00f96b504bf6f52c7c2f12bdedd0f667a9ef685db9908deba1ebd56756d64182"),
    (11587284195, "fd51551a392ca9d3a7c50770f946da5fa0559f3f1feacec78e89c6dbb928e0de"),
    (16186107441, "daa439632055648a87b8c0e57c256cedd325940b5911d75725ad1f62b3782e7d"),
    (12998791953, "1156e751bbb3a88bd31f11ca75826bfc0f903032ec9d048ea605bddc583f0a7b"),
]
CHUNK = 32 * 1024**2


def archive_dir():
    """An explicitly selected disk can hold the 83.85 GB of compressed speech."""
    return Path(os.environ.get("CUTLINE_NV_ARCHIVES", BASE / "archives"))


def slices(index, folder=None):
    folder = folder or archive_dir()
    length, _ = PARTS[index]
    return [
        (folder / f"part_{index}-{i:04}.chunk", start, min(start + CHUNK, length))
        for i, start in enumerate(range(0, length, CHUNK))
    ]


def present(path, a, b):
    return path.is_file() and path.stat().st_size == b - a


def request(index, item):
    path, a, b = item
    if present(path, a, b):
        return 0
    partial = path.with_suffix(".partial")
    for attempt in range(6):
        result = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "150",
                "--connect-timeout",
                "20",
                "--range",
                f"{a}-{b - 1}",
                "--max-filesize",
                str(b - a),
                f"{SOURCE}/part_{index}.tar.gz",
                "-o",
                str(partial),
                "-w",
                "%{http_code}",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout == "206" and present(partial, a, b):
            partial.replace(path)
            return b - a
        print(
            "Retrying",
            path.name,
            attempt + 1,
            result.stdout,
            result.stderr.strip()[:120],
            flush=True,
        )
        if attempt < 5:
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"Byte range failed for part {index}, offset {a}")


def verify(index):
    h = hashlib.sha256()
    for path, a, b in slices(index):
        if not present(path, a, b):
            raise IOError(f"Missing or incomplete chunk {path}")
        with path.open("rb") as file:
            for piece in iter(lambda: file.read(2**20), b""):
                h.update(piece)
    if h.hexdigest() != PARTS[index][1]:
        raise ValueError(f"Checksum mismatch for part {index}. Kept for inspection.")


def capacity(index):
    folder = archive_dir()
    folder.mkdir(parents=True, exist_ok=True)
    items = slices(index)
    need = sum(b - a for path, a, b in items if not present(path, a, b))
    if need and shutil.disk_usage(folder).free < need + 9 * 1024**3:
        raise RuntimeError(
            "Insufficient space to keep this archive plus working margin. "
            "Set CUTLINE_NV_ARCHIVES to a larger disk. Existing data is intact."
        )
    return items, need


def download(index, workers=3):
    items, need = capacity(index)
    began = time.monotonic()
    size = 0
    print("Starting part", index, "remaining MB", round(need / 1e6), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, delta in enumerate(pool.map(lambda x: request(index, x), items), 1):
            size += delta
            if n == 3 or n % 16 == 0 or n == len(items):
                print(
                    index,
                    n,
                    len(items),
                    round(size / 1e6),
                    "MB downloaded",
                    round(size / 1e6 / max(0.1, time.monotonic() - began), 1),
                    "MB/s",
                    flush=True,
                )
    verify(index)
    print(
        "Verified SHA256 for part",
        index,
        round(time.monotonic() - began, 1),
        "seconds",
        flush=True,
    )


class Segments(io.RawIOBase):
    def __init__(self, paths):
        self.remaining = iter(paths)
        self.file = None

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.file is None:
                path = next(self.remaining, None)
                if path is None:
                    return 0
                self.file = path.open("rb")
            n = self.file.readinto(buf)
            if n:
                return n
            self.file.close()
            self.file = None

    def close(self):
        if self.file is not None:
            self.file.close()
        super().close()


@contextlib.contextmanager
def members(index):
    with (
        Segments([p for p, _, _ in slices(index)]) as parts,
        io.BufferedReader(parts, 2**20) as raw,
        gzip.GzipFile(fileobj=raw, mode="rb") as gz,
    ):
        with tarfile.open(fileobj=gz, mode="r|", bufsize=256 * 1024) as archive:
            yield archive
        # Drain the gzip checksum and any trailing tar padding.
        while gz.read(2**20):
            pass


def rolling_paths(index, workers):
    """Stream through a bounded window of requests and retain every range."""
    items, _ = capacity(index)
    started = time.monotonic()
    done = 0
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def submit(item):
            p, a, b = item
            pending.append((p, a, b, pool.submit(request, index, item)))

        for item in items[:workers]:
            submit(item)
        for i in range(len(items)):
            path, a, b, result = pending.popleft()
            result.result()
            if i + workers < len(items):
                submit(items[i + workers])
            if not present(path, a, b):
                raise ValueError("Short range")
            yield path
            done += b - a
            if i % 5 == 0 or i + 1 == len(items):
                print(
                    index,
                    i + 1,
                    len(items),
                    round(done / 1e6),
                    "MB downloaded",
                    round(done / 1e6 / max(0.01, time.monotonic() - started), 1),
                    "MB/s",
                    flush=True,
                )
                status = BASE / f"rolling-{index}.bytes"
                tmp = status.with_suffix(".tmp")
                tmp.write_text(str(done))
                tmp.replace(status)


class HashSegments(Segments):
    def __init__(self, paths):
        super().__init__(paths)
        self.digest = hashlib.sha256()

    def readinto(self, buf):
        n = super().readinto(buf)
        self.digest.update(memoryview(buf)[:n])
        return n


@contextlib.contextmanager
def rolling_members(index, workers):
    print("Opening bounded stream", index, flush=True)
    with (
        contextlib.closing(rolling_paths(index, workers)) as paths,
        HashSegments(paths) as segments,
        io.BufferedReader(segments, 2**20) as raw,
        gzip.GzipFile(fileobj=raw, mode="rb") as gz,
    ):
        with tarfile.open(fileobj=gz, mode="r|", bufsize=256 * 1024) as archive:
            yield archive
        while gz.read(2**20):
            pass
        if segments.digest.hexdigest() != PARTS[index][1]:
            raise ValueError(f"Checksum mismatch in part {index}, no samples published")
        print("Verified SHA256 for part", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=int, choices=range(len(PARTS)))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    download(args.part, args.workers)
