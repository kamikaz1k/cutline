"""Build training features once for several runs with identical acoustic inputs.

Only the training and development examples are stored. The per-epoch crops,
masking, stochastic model layers and optimization still run independently.
"""

import hashlib
from copy import copy
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

from .features import FileFeatures
from .model import SPAN


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(args, train, dev, builder):
    """Bind to the original ordered manifests, file versions and feature settings."""
    names = (
        "right",
        "normalize",
        "agc",
        "seed",
        "teacher",
        "skip_podcast_teacher",
        "augment",
        "context_copies",
        "voice_copies",
        "real_copies",
        "interview_copies",
        "podcast_copies",
        "threads",
    )
    sha = hashlib.sha256()
    sha.update(json.dumps({k: getattr(args, k) for k in names}, sort_keys=True).encode())
    sha.update(
        repr((sys.version_info[:2], torch.__version__, np.__version__, scipy.__version__)).encode()
    )
    sha.update(inspect.getsource(builder).encode())
    for name in ("model.py", "data.py", "augment.py", "level.py", "features.py", "vocabulary.py"):
        sha.update(Path(__file__).with_name(name).read_bytes())
    for root in args.data:
        sha.update(str(root).encode())
        for label in ("characters.npz", "characters.sha256"):
            path = root / label
            if path.exists():
                sha.update(digest(path).encode())
    for rows in (train, dev):
        sha.update(str(len(rows)).encode())
        for row in rows:
            st = row["path"].stat()
            sha.update(str((row, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)).encode())
    return sha.hexdigest()


def write(folder, fingerprint, sets):
    folder = Path(folder)
    raw, data = folder / "frames.f16", folder / "labels.npz"
    if (folder / "ready.json").exists() or data.exists():
        raise FileExistsError("Use a new folder for prepared features")
    index, labels = [], []
    for part in sets:
        for feature, *tensors in part:
            if not isinstance(feature, FileFeatures) or len(tensors) not in (1, 2):
                raise ValueError("Expected disk-backed training features")
            for tensor in tensors:
                if tensor.dtype != torch.int8 or tensor.shape != (feature.frames - SPAN + 1,):
                    raise ValueError("Unexpected training label shape")
                labels.append(tensor.numpy())
            index.append((feature.offset, feature.frames, len(tensors)))
    with data.open("xb") as f:
        np.savez(f, idx=np.array(index, dtype=np.int64), labels=np.concatenate(labels))
    info = dict(
        key=fingerprint,
        train=len(sets[0]),
        dev=len(sets[1]),
        features_sha256=digest(raw),
        labels_sha256=digest(data),
    )
    temp = folder / "ready.pending"
    temp.write_text(json.dumps(info, indent=2) + "\n")
    temp.replace(folder / "ready.json")
    print("Prepared", len(index), "examples", folder, flush=True)


def read(folder, fingerprint):
    folder = Path(folder)
    meta = json.loads((folder / "ready.json").read_text())
    if fingerprint != meta["key"]:
        raise ValueError("Feature inputs or recipe changed. Prepare a fresh directory.")
    raw, data = folder / "frames.f16", folder / "labels.npz"
    if digest(raw) != meta["features_sha256"] or digest(data) != meta["labels_sha256"]:
        raise ValueError("Damaged prepared features or labels")
    with np.load(data, allow_pickle=False) as disk:
        idx, labels = disk["idx"], torch.from_numpy(disk["labels"])
    if idx.shape != (meta["train"] + meta["dev"], 3) or idx.dtype != np.int64:
        raise ValueError("Unexpected feature index")
    if labels.dtype != torch.int8 or labels.ndim != 1:
        raise ValueError("Unexpected packed labels")
    stream = raw.open("rb", buffering=0)
    try:
        examples = []
        pos, maximum = 0, raw.stat().st_size
        for offset, frames, count in idx.tolist():
            if count not in (1, 2) or frames < SPAN or offset < 0 or offset + frames * 128 > maximum:
                raise ValueError("Invalid feature index")
            length = frames - SPAN + 1
            segments = tuple(labels[pos + i * length : pos + (i + 1) * length] for i in range(count))
            examples.append((FileFeatures(stream.fileno(), offset, frames), *segments))
            pos += length * count
        if pos != len(labels):
            raise ValueError("Packed training label mismatch")
        return stream, [examples[: meta["train"]], examples[meta["train"] :]]
    except BaseException:
        stream.close()
        raise


def for_training(args, train, dev, builder):
    """Allow a smaller recipe to omit the final block of podcast augmentations.

    build_features appends these copies after all other inputs. Its full source
    is in the signature. Nothing else about the feature recipe can differ.
    """
    expected = json.loads((args.prepared / "ready.json").read_text())["key"]
    requested = key(args, train, dev, builder)
    if requested == expected:
        return read(args.prepared, requested)
    if args.podcast_copies != 0:
        raise ValueError("Feature inputs or recipe changed. Prepare a fresh directory.")
    larger = copy(args)
    larger.podcast_copies = 1
    stream, sets = read(args.prepared, key(larger, train, dev, builder))
    n = sum(r["source"] == "NaturalVoices" and bool(r["events"]) for r in train)
    if n:
        del sets[0][-n:]
    return stream, sets
