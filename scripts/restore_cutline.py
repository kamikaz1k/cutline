"""Restore selected Cutline files without overwriting local work.

A group alone prints a plan. Run from the project root with Python 3.11+.
See backups/README.md for dependencies and required local source material.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BACKUPS = ROOT / "backups"
RECOVERY = ROOT / "artifacts/detection/earlybird-recovery"
HUB = {"model": "model", "predictions": "dataset"}
LOCAL = {
    "packed": ("Earlybird packed", "layers packed"),
    "probe": ("probe dev test",),
    "front": ("front",),
    "stock": ("stock",),
}


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def destination(root, name):
    """Reject absolute paths, traversal, symlinked parents and non-regular targets."""
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or str(relative) != name:
        raise ValueError(f"Invalid relative path {name!r}")
    if relative.parts[0] not in {"models", "apple", "podcasts", "artifacts"}:
        raise ValueError(f"Unexpected directory in {name!r}")
    path = root / relative
    if path.resolve() != path or path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Unsafe destination {name!r}")
    return path


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"] or sha(path) != entry["sha256"]:
        raise ValueError(f"Checksum or size mismatch for {entry.get('path', path.name)}")


def inventory(group, prefix=""):
    name = HUB.get(group, "cleanup-20261230")
    data = read(BACKUPS / (name + ".json"))
    files = data["files"]
    if data["version"] != 1 or sum(f["size"] for f in files) != data["bytes"]:
        raise ValueError("Invalid inventory or byte total")
    if len({f["path"] for f in files}) != len(files):
        raise ValueError("Duplicate inventory entry")
    result = {}
    for item in files:
        if group in LOCAL and item["group"] not in LOCAL[group]:
            continue
        key = item["path"]
        if prefix and not Path(key).is_relative_to(prefix):
            continue
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]) or item["size"] < 0:
            raise ValueError(f"Invalid checksum or size for {key}")
        destination(ROOT, key)
        result[key] = item
    if not result:
        raise ValueError("No files match the requested group or project-relative path")
    return result


def install(root, scratch, source, entry, write):
    """Publish a verified scratch file atomically, without opening an existing target for writing."""
    source = source.resolve(strict=True)
    if not source.is_relative_to(scratch.resolve(strict=True)):
        raise ValueError("Expected an isolated scratch file")
    verify(source, entry)
    if write:
        target = destination(root, entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        destination(root, entry["path"])
        os.link(source, target)  # No overwrite even if another process just created target.


def downloads(group, files, scratch):
    from huggingface_hub import HfApi

    typ = HUB[group]
    pin = read(BACKUPS / "remotes.json")[typ]
    if not re.fullmatch("[a-f0-9]{40}", pin["revision"]):
        raise ValueError("Expected a pinned commit")
    if sha(BACKUPS / (typ + ".json")) != pin["manifest_sha256"]:
        raise ValueError("Local manifest differs from pinned backup")
    api = HfApi()
    for name in files:
        with tempfile.TemporaryDirectory(dir=scratch) as empty:
            path = api.hf_hub_download(
                pin["id"], name, repo_type=typ, revision=pin["revision"],
                cache_dir=empty, force_download=True,
            )
            yield name, Path(path)


def unpack(folder, entry):
    name = entry["file"]
    if Path(name).name != name:
        raise ValueError("Invalid pack name")
    src = folder / name
    verify(src, entry)
    return subprocess.check_output(["zstd", "--single-thread", "-qdc", str(src)])


def packed(files, scratch):
    import numpy as np

    pilot = "artifacts/detection/earlybird-pilot/features-train-"
    if any(name.startswith(pilot) for name in files):
        directory = RECOVERY / "train"
        offset = 0
        for part in read(directory / "index.json")["parts"]:
            wanted = []
            for shard in range(part["shards"]):
                for index, kind in enumerate(("main", "shift")):
                    key = f"{pilot}{kind}/taps-{offset + shard:04}.npy"
                    if key in files:
                        wanted.append((key, shard, index))
            offset += part["shards"]
            if not wanted:
                continue
            with np.load(io.BytesIO(unpack(directory, part)), allow_pickle=False) as arrays:
                for key, shard, index in wanted:
                    path = scratch / "taps.npy"
                    np.save(path, arrays[f"{shard}_x"][index], allow_pickle=False)
                    yield key, path
                    path.unlink()  # Release the temporary name before creating the next array.

    key = "artifacts/detection/earlybird-recovery/probe/train.npy"
    if key in files:
        directory = RECOVERY / "probe/train"
        parts = read(directory / "index.json")["parts"]
        n = sum(part["ticks"] for part in parts)
        path = scratch / "train.npy"
        with path.open("xb") as out:
            np.lib.format.write_array_header_1_0(
                out, {"descr": "|i1", "fortran_order": False, "shape": (n, 2048)}
            )
            for part in parts:
                block = unpack(directory, part)
                if len(block) != 2048 * part["ticks"]:
                    raise ValueError("Inconsistent layer dimensions")
                out.write(block)
        yield key, path


def verify_inputs(group):
    """Check the recipe, encoder, clip order and all source shards without running an encoder."""
    import numpy as np

    if not __debug__:
        raise RuntimeError("The original integrity checks require Python without -O")
    if group == "stock":
        from detection.nemotune import predict
        from detection.nemotune.artifacts import check_base

        check_base()
        index, lens, order = predict.data("dev")
        cache = predict.path_for("dev", "stock")
        expected = {
            "model": index["model"],
            "index": sha(predict.ROOT / "dev/index.json"),
            "prog": sha(Path(predict.__file__)),
            "weights": {},
        }
        if read(cache / "source.json") != expected or read(cache / "complete.json")["source"] != expected:
            raise ValueError("Stock cache provenance has changed")
        count = sum(len(ids) for _, ids, _, _ in predict.parts("dev", index, lens, order))
        if count != index["clips"]:
            raise ValueError("Incomplete development prefixes")
        reference = read(predict.TRAIN / "index.json")["parts"][0]
        if reference["file"] != "reference.npz":
            raise ValueError("Missing training reference")
        verify(predict.TRAIN / reference["file"], reference)
        print(f"Verified frozen model, code, reference, {len(index['parts'])} prefixes and {count:,} clips.")
        return

    from detection.student import front

    index, rows, lens, order = front.source("train")
    folder = front.C20 / "train"
    source = read(front.ROOT / "train-front/source.json")
    if source != {"program": sha(Path(front.__file__)), "index": sha(folder / "index.json"),
                  "weights": sha(front.SPEECH)}:
        raise ValueError("Front-end cache provenance has changed")
    if source["weights"] != read(front.WEIGHTS / "detector.json")["encoder_sha256"]:
        raise ValueError("Mismatched front-end model")
    marks = front.phones("train", rows)
    count = 0
    for part in index["parts"]:
        file = folder / part["file"]
        verify(file, part)
        ids = order[count:count + part["clips"]]
        events = []
        with np.load(file, allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["lengths"], lens[ids])
            kinds = pack["kind"]
            for i, row_id in enumerate(ids):
                row = rows[row_id]
                if row["kind"] != ("ordinary", "confusable", "target")[kinds[i]]:
                    raise ValueError("Changed clip order")
                front.pcm(row)  # validates PCM length, format and SHA-256 without inference
                for c, (a, b), sound in zip(row["labels"], row["times"], marks.get(row["id"], []), strict=True):
                    events.append((i, c, a, b, sound or a))
            np.testing.assert_array_equal(pack["events"], np.asarray(events, np.int32).reshape(-1, 5))
        count += len(ids)
    if count != len(rows):
        raise ValueError("Incomplete front-end inputs")
    print(f"Verified model, code, {len(index['parts'])} prefixes and {count:,} recordings with label alignment.")


def rebuild(group, files, scratch):
    """Reuse the original frozen transforms in a new folder, even when old receipts still exist."""
    # These pipelines use assertions for data integrity. Never run them optimized.
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if group == "probe":
        # Load the original scoring lock before redirecting only the output directory.
        from detection.recovery import probe_eval, probe_inputs

        probe_eval.locked()
        with patch.object(probe_inputs, "ROOT", scratch):
            for key in files:
                probe_inputs.materialize(Path(key).stem)
                yield key, scratch / Path(key).name
        return
    if group == "front":
        from detection.student import front

        with patch.object(front, "ROOT", scratch), patch.object(front, "publish", lambda **_: None):
            front.main(limit=3072, rest=0.075)
        directory = scratch / "train-front"
    elif group == "stock":
        from detection.nemotune import predict

        directory = scratch / "stock"
        with patch.object(predict, "path_for", lambda *_: directory), patch.object(
            predict, "publish", lambda **_: None
        ):
            # The standalone stock pass used smaller batches than the later head sweeps.
            # Changing their last partial batch changes float16 kernel results.
            predict.generate("dev", "stock", limit=1344, rest=0.045)
    else:
        raise ValueError("Unsupported local group")
    for key in files:
        yield key, directory / Path(key).name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=[*HUB, *LOCAL])
    p.add_argument("--prefix", default="", help="A file or directory relative to the project root")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--verify-inputs", action="store_true", help="Check all front or stock inputs offline, without inference")
    actions.add_argument("--check", action="store_true", help="Hash existing files and report any missing files")
    actions.add_argument("--verify-source", action="store_true", help="Restore to scratch and verify without installing")
    actions.add_argument("--restore", action="store_true", help="Verify existing files and restore missing files only")
    args = p.parse_args()
    if Path.cwd().resolve() != ROOT:
        p.error("Run from the checkout root")
    if args.verify_inputs:
        if args.group not in {"front", "stock"} or args.prefix:
            p.error("--verify-inputs takes the whole front or stock group")
        verify_inputs(args.group)
        return 0
    if args.prefix and args.group in {"front", "stock"}:
        p.error("The original encoder recomputes this entire group in one pass. Omit --prefix.")
    files = inventory(args.group, args.prefix)
    missing = {}
    for name, entry in files.items():
        path = destination(ROOT, name)
        if not path.exists():
            missing[name] = entry
        elif args.check or args.restore:
            verify(path, entry)
    print(f"{args.group}   {len(files):,} files   {sum(f['size'] for f in files.values()):,} bytes")
    print(f"Missing   {len(missing):,} files   {sum(f['size'] for f in missing.values()):,} bytes")
    if args.check:
        return int(bool(missing))
    if not (args.restore or args.verify_source):
        print("Plan only. Use --restore to fill missing files or --verify-source for a scratch restore.")
        return 0
    todo = files if args.verify_source else missing
    if not todo:
        print("Every selected file already matches the inventory.")
        return 0
    seen = set()
    with tempfile.TemporaryDirectory(prefix=".cutline-restore-", dir=ROOT) as temp:
        scratch = Path(temp)
        if args.group in HUB:
            incoming = downloads(args.group, todo, scratch)
        elif args.group == "packed":
            incoming = packed(todo, scratch)
        else:
            incoming = rebuild(args.group, todo, scratch)
        for name, source in incoming:
            if name in seen or name not in todo:
                raise ValueError(f"Unexpected output {name}")
            install(ROOT, scratch, source, todo[name], args.restore)
            seen.add(name)
            if len(seen) % 50 == 0 or len(seen) == len(todo):
                print(f"Verified {len(seen):,} / {len(todo):,}", flush=True)
    if seen != todo.keys():
        raise ValueError("Incomplete recovery")
    print("Restored missing files." if args.restore else "Scratch restore verified. Local files unchanged.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
