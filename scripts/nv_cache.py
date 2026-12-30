"""Pin byte-for-byte copies of Cutline inputs outside the working outputs.

This tool never opens a network connection. On APFS, clonefile gives an
independent file sharing its original storage until either copy is edited.
"""

import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys

from .nv_transfer import BASE, PARTS, present, slices, verify
from .nv_select import PLAN, digest, key, part_file, path_for, save

ROOT = BASE.parent
DETECTION = ROOT.parent / "detection"
MODELS = Path("models")
CACHE = Path("data-cache/cutline-v1")
DATA = ROOT / "podcast"
GROUPS = ("base", "podcasts", "labels", "archives", "release", "streaming", "features", "detection")
OLD = (
    "public",
    "cv",
    "cv-adapt",
    "collected",
    "kokoro",
    "voice-training",
    "interviews",
    "libri",
    "calls",
    "conversation",
    "expressive",
)


def tree(path):
    if not path.is_dir():
        raise FileNotFoundError(path)
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {p}")
        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
            yield p


def wanted(group):
    if group == "base":
        yield from tree(MODELS / "training")
        for model in ("phonetic", "detector"):
            for suffix in (".pt", ".json"):
                yield MODELS / "matchbox" / (model + suffix)
        for name in OLD:
            yield from tree(ROOT / name)
    elif group == "podcasts":
        yield PLAN
        sha = digest(PLAN)
        plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
        for i, (_, signature) in enumerate(PARTS):
            metadata = part_file(i)
            part = json.loads(metadata.read_text())
            if part["plan"] != sha or part["source"] != signature:
                raise ValueError("Stale source records")
            yield metadata
            for row in part["rows"]:
                yield path_for(plan.pop(row["key"]))
        if plan:
            raise ValueError("Missing selected recordings")
    elif group == "labels":
        yield BASE / "overlap.json"
        for i in range(len(PARTS)):
            for name in (f"ctc-{i}.json", f"labels-{i}.jsonl", f"spikes-{i}.npz"):
                yield BASE / name
        for split in ("train", "dev", "test"):
            yield DATA / split / "index.jsonl"
        for name in (
            "characters.sha256",
            "characters.npz",
            "excluded.jsonl",
            "audit.json",
            "quality.json",
        ):
            yield DATA / name
    elif group == "archives":
        # Keep older interrupted ranges too, without treating them as verified.
        for i in range(len(PARTS)):
            for p, a, b in slices(i, BASE / "archives"):
                if present(p, a, b):
                    yield p
        for p in sorted((BASE / "staging").glob("part_*.partial")):
            if p.is_file():
                yield p
    elif group == "streaming":
        from detection.assets import source_files

        yield from source_files()
    elif group == "features":
        yield DETECTION / "sample.json"
        for split in ("train", "dev", "test"):
            yield DETECTION / (split + ".jsonl")
            for prefix in ("acoustic-", "nemotron-80-"):
                folder = DETECTION / (prefix + split)
                if not (folder / "summary.json").is_file():
                    raise ValueError("Incomplete derived features")
                yield from tree(folder)
            if split != "train":
                yield from tree(DETECTION / ("nemotron-320-" + split))
                yield DETECTION / f"parakeet-{split}.json"
        yield from tree(DETECTION / "teaching")
    elif group == "detection":
        yield DETECTION / "Cutline-small.zip"
        for wheel in sorted((MODELS / "detection/offline").glob("pocketsphinx-*.whl")):
            yield wheel
        for example in sorted(DETECTION.glob("Example-500-*.wav")):
            yield example
        for name in ("prefix-head", "onset-head"):
            if (DETECTION / name / "selection.json").is_file():
                yield MODELS / "detection" / (name + ".pt")
                yield from tree(DETECTION / name)
        for name in (
            "early-head",
            "small-distilled",
            "small-labels",
            "branch-labels",
            "branch-teacher",
        ):
            for suffix in (".pt", ".npz", ".json"):
                yield MODELS / "detection" / (name + suffix)
            yield from tree(DETECTION / name)
        for config in (
            "early-presets.json",
            "early-smooth.json",
            "early-staged.json",
            "branch-selection.json",
        ):
            yield MODELS / "detection" / config
        for file in sorted((MODELS / "detection").glob("encoder-*")):
            if file.suffix in (".json", ".safetensors"):
                yield file
        for path in sorted(DETECTION.glob("*.json")):
            if path.name not in ("parakeet-test.json", "parakeet-dev.json", "sample.json"):
                yield path
        for path in sorted(DETECTION.glob("demo-*.jsonl")):
            yield path
        for path in sorted(DETECTION.glob("compressed-*-*")):
            if path.is_dir():
                yield from tree(path)
        if (DETECTION / "replay").is_dir():
            yield from tree(DETECTION / "replay")
    elif group == "release":
        selection = BASE / "validation/selection.json"
        info = json.loads(selection.read_text())
        yield selection
        for name in ("phonetic", *info["alternatives"]):
            if not name.isascii() or not name.replace("-", "").isalnum():
                raise ValueError("Invalid checkpoint name")
            yield BASE / "validation" / name / "grid.json"
            yield BASE / "validation" / name / "preview.json"
            if name != "phonetic":
                yield BASE / "progress" / (name + ".json")
        for name in ("podcast-detector", *info["alternatives"]):
            for suffix in (".pt", ".json"):
                yield MODELS / "matchbox" / (name + suffix)
        for policy in ("original", "tuned", "candidate"):
            for suffix in ("", "_quiet"):
                yield BASE / "evaluation" / f"{policy}{suffix}-cases.json"
        for summary in (
            "evaluation/results.json",
            "evaluation/timing-breakdown.json",
            "legacy-test/results.json",
            "native/ane-plan.json",
            "native/Filtered.wav",
            "native/Filtered.json",
            "native/demo-listen.json",
            "native/podcasts.json",
            "native/verification.json",
            "native/live-calls.json",
            "native/listen.json",
            "native/paced.json",
            "native/previous-sets.json",
        ):
            yield BASE / summary
        yield ROOT / "Cutline-Podcasts.zip"
        yield BASE / "training-code.zip"
        for evidence in (ROOT / "Cutline-progress.html", BASE / "native/simulator.png"):
            if evidence.is_file():
                yield evidence
        for profile in ("warm-speed-refine.json", "warm-speed-timing.json"):
            if (BASE / profile).is_file():
                yield BASE / profile
    else:
        raise ValueError("Unknown cache group")


if sys.platform == "darwin":
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    clonefile.restype = ctypes.c_int


def duplicate(src, out):
    """An independent, no-overwrite copy. Never change an existing destination."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        if clonefile(os.fsencode(src), os.fsencode(out), 0):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(out))
    else:
        if shutil.disk_usage(out.parent).free < 6 * 2**30 + src.stat().st_size:
            raise OSError("Insufficient free space to make separate offline copies")
        with src.open("rb") as f, out.open("xb") as dest:
            shutil.copyfileobj(f, dest, length=2**20)


def location(path):
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.is_relative_to(ROOT)
        and not path.is_relative_to(DETECTION)
        and not path.is_relative_to(MODELS)
    ):
        raise ValueError(f"Disallowed source path {path}")
    out = CACHE / "files" / path
    if any(p.is_symlink() for p in (path, out, *path.parents, *out.parents)):
        raise ValueError(f"Unexpected link in {path}")
    return out


def index(group):
    return CACHE / f"{group}.jsonl"


def read_index(group):
    path = index(group)
    info = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != info["manifest_sha256"] or info["group"] != group:
        raise ValueError("Cache manifest changed")
    return [json.loads(row) for row in path.read_text().splitlines()]


def pin(group):
    """Pin a single snapshot. Re-running the command verifies existing copies."""
    if index(group).with_suffix(".json").exists():
        return check(group, "verify")
    rows = []
    size = 0
    for path in wanted(group):
        dst = location(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if not dst.exists():
            duplicate(path, dst)
        n = path.stat().st_size
        h = digest(path)
        if dst.stat().st_size != n or digest(dst) != h:
            raise ValueError(f"Different bytes for {path}. No copy overwritten.")
        rows.append(json.dumps([str(path), n, h], separators=(",", ":")) + "\n")
        size += n
        if len(rows) % 10000 == 0:
            print(group, len(rows), "files pinned", flush=True)
    if not rows:
        raise ValueError("Empty snapshot")
    path = index(group)
    save(path, "".join(rows).encode())
    info = dict(group=group, files=len(rows), bytes=size, manifest_sha256=digest(path))
    save(path.with_suffix(".json"), (json.dumps(info, indent=2) + "\n").encode())
    print("Pinned", info, flush=True)


def check(group, action):
    stats = Counter()
    for name, size, expected in read_index(group):
        path = Path(name)
        copy = location(path)
        if not copy.is_file() or copy.stat().st_size != size or digest(copy) != expected:
            raise ValueError(f"Cache mismatch: {copy}")
        if action == "restore" and not path.exists():
            duplicate(copy, path)
            stats["restored"] += 1
        if action != "cached" and (
            not path.is_file() or path.stat().st_size != size or digest(path) != expected
        ):
            raise ValueError(f"Missing or different working file {path}. No file overwritten.")
        stats.update(files=1, bytes=size)
    print(group, "verified", dict(stats), flush=True)


def status():
    result = {"snapshots": {}, "archives": []}
    for group in GROUPS:
        p = index(group).with_suffix(".json")
        if p.is_file():
            result["snapshots"][group] = json.loads(p.read_text())
    for i, (n, sha) in enumerate(PARTS):
        available = sum(b - a for p, a, b in slices(i) if present(p, a, b))
        if available == n:
            verify(i)
        result["archives"].append(
            dict(
                part=i,
                retained_bytes=available,
                source_bytes=n,
                complete_verified=available == n,
                expected_sha256=sha,
            )
        )
    result["source_bytes"] = sum(o["source_bytes"] for o in result["archives"])
    result["retained_bytes"] = sum(o["retained_bytes"] for o in result["archives"])
    print(json.dumps(result, indent=2))


def main():
    global CACHE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pin", "verify", "cached", "restore", "status"))
    p.add_argument("groups", nargs="*", help=" ".join(GROUPS))
    p.add_argument(
        "--from-cache",
        type=Path,
        help="Read an existing snapshot from another workspace",
    )
    args = p.parse_args()
    if args.from_cache:
        if args.action not in ("cached", "restore", "verify"):
            p.error("--from-cache only reads existing snapshots")
        CACHE = args.from_cache.expanduser().resolve(strict=True)
        if not CACHE.is_dir():
            p.error("Expected a cache directory")
    if args.action == "status":
        return status()
    for group in args.groups or GROUPS[:3]:
        if group not in GROUPS:
            p.error(f"Unknown group {group}")
        if args.action == "pin":
            pin(group)
        else:
            check(group, args.action)


if __name__ == "__main__":
    main()
