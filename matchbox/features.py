"""Bounded-memory training feature store. A single private temporary file per run."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tempfile

import torch


@dataclass(frozen=True, slots=True)
class FileFeatures:
    fd: int
    offset: int
    frames: int

    def crop(self, start, stop):
        if not 0 <= start < stop <= self.frames:
            raise ValueError("Invalid feature slice")
        size = (stop - start) * 128
        buf = os.pread(self.fd, size, self.offset + start * 128)
        if len(buf) != size:
            raise IOError("Short feature read")
        return torch.frombuffer(bytearray(buf), dtype=torch.float16).reshape(-1, 64).T


class FeatureCache:
    def __init__(self, folder, output=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = (
            tempfile.TemporaryFile(dir=self.folder, buffering=0)
            if output is None
            else Path(output).open("xb", buffering=0)
        )
        self.next_check = 0

    def add(self, features):
        if features.ndim != 2 or features.shape[0] != 64 or features.device.type != "cpu":
            raise ValueError("Expected 64 CPU feature channels")
        offset = self.file.tell()
        if offset >= self.next_check:
            if shutil.disk_usage(self.folder).free < 6 * 2**30:
                raise OSError("Insufficient storage for temporary feature cache")
            self.next_check = offset + 64 * 2**20
        data = features.T.half().contiguous().numpy()
        if self.file.write(data) != data.nbytes:
            raise IOError("Short feature write")
        return FileFeatures(self.file.fileno(), offset, len(data))

    def close(self):
        self.file.close()
