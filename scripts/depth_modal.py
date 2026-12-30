"""One temporary Modal volume and a single isolated worker for the depth sweep."""

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from detection.depth import DEPTHS, SEED, SNAPS
from detection.depth.common import (
    BASE,
    CAD,
    INDEX,
    REF,
    ROOT,
    SOURCE,
    SPLIT_SHA,
    TEACHERS,
    publish,
    read,
    sha,
    write,
)
from scripts.cadence_modal import files
from scripts.cadence_modal import sources as verified_prefixes

if Path.cwd() != PROJECT or not __debug__:
    raise SystemExit("Project root and enabled checks required")
VOLUME = "cutline-depth-dd11b27d2080"
RECEIPT = ROOT / "volume.json"
SCORES = "dd11b27d2080451383ad461f331a8f34cf6024a0711bc2fbc181f40c88f3d82f"


def volume(create=False):
    if (ROOT / "removed.json").exists():
        raise RuntimeError("Staging closed")
    fresh = not RECEIPT.exists()
    if fresh:
        assert create
        modal.Volume.objects.create(VOLUME, version=1, environment_name="main")
    v = modal.Volume.from_name(VOLUME, environment_name="main")
    v.hydrate()
    details = {"name": VOLUME, "id": v.object_id, "input": SOURCE, "targets": SCORES}
    if fresh:
        write(RECEIPT, details)
    assert read(RECEIPT) == details
    return v


def sources():
    assert sha(INDEX) == SCORES and sha(CAD / "train/index.json") == SOURCE
    info = read(INDEX)
    assert (
        info["split"] == "train"
        and info["source"] == SOURCE
        and info["teacher"] == TEACHERS
    )
    records = [rec for group in verified_prefixes() for rec in group]
    assert len(records) == 124 and sha(dict(records)["train/reference.npz"]) == REF
    for i, item in enumerate(info["parts"]):
        p = ROOT / "targets" / f"scores-{i:03d}.npz"
        assert p.resolve().parent == PROJECT / ROOT / "targets" and not p.is_symlink()
        assert {"file": p.name, "sha256": sha(p), "size": p.stat().st_size} == item
        with zipfile.ZipFile(p) as z:
            assert sorted(z.namelist()) == ["lengths.npy", "original.npy", "rapid.npy"]
        records.append(("train/" + p.name, p))
    records.append(("train/teachers.json", INDEX))
    assert len(dict(records)) == len(records) == 246
    return records


def upload():
    items = sources()
    v = volume(True)
    start = time.monotonic()
    wanted = {name: p.stat().st_size for name, p in items}
    ready = files(v)
    assert all(n in wanted and wanted[n] == s for n, s in ready.items())
    total = sum(wanted.values())
    done = sum(ready.values())
    publish(upload=1, sent=done, bytes=total, connected=1, interrupted=0)
    remaining = [(key, p) for key, p in items if key not in ready]
    for j in range(0, len(remaining), 8):
        part = remaining[j : j + 8]
        with v.batch_upload() as batch:
            for key, p in part:
                batch.put_file(p, "/" + key)
        done += sum(wanted[n] for n, _ in part)
        print(
            j + len(part) + len(ready),
            "/",
            len(items),
            round(done / 1e6, 1),
            "MB",
            round(time.monotonic() - start, 1),
            "s",
            flush=True,
        )
        publish(sent=done, files=j + len(part) + len(ready), bytes=total)
    assert files(v) == wanted and done == total
    write(
        ROOT / "transfer.json",
        {
            "sha": SOURCE,
            "targets": SCORES,
            "seconds": time.monotonic() - start,
            "bytes": total,
            "files": len(items),
            "resumed": len(ready),
        },
    )
    publish(upload=2)


def bundle():
    archive = io.BytesIO()
    sources = [
        "__init__.py",
        "head.py",
        "nemotune/__init__.py",
        "nemotune/task.py",
        "nemotune/encoder.py",
        "nemotune/fit.py",
        "cadence/__init__.py",
        "cadence/fit.py",
        "cadence/task.py",
        "student/__init__.py",
        "student/model.py",
        "depth/__init__.py",
        "depth/fit.py",
    ]
    with zipfile.ZipFile(archive, "w") as z:
        for rel in sources:
            path = Path("detection") / rel
            assert (
                path.is_file() and not path.is_symlink() and path.stat().st_size < 40000
            )
            z.writestr(
                zipfile.ZipInfo(str(path), (2026, 12, 29, 0, 0, 0)), path.read_bytes()
            )
    data = archive.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    folder = ROOT / ("run-" + digest[:14])
    folder.mkdir(exist_ok=True)
    path = folder / "worker.zip"
    if not path.exists():
        path.write_bytes(data)
    assert sha(path) == digest
    return path


def train():
    assert read(ROOT / "transfer.json")["targets"] == SCORES
    archive = bundle()
    folder = archive.parent
    spec = {
        "folder": folder.name,
        "recipe": sha(archive),
        "index": SOURCE,
        "targets": SCORES,
        "manifest": SPLIT_SHA,
        "base": BASE,
        "ref": REF,
        "protocol": sha(Path("docs/DEPTH_PROTOCOL.md")),
    }
    assert not (folder / "run.json").exists() and not (ROOT / "run.json").exists()
    v = volume()
    assert files(v) == {n: p.stat().st_size for n, p in sources()}
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install("numpy==2.2.6", "torch==2.8.0")
        .add_local_file(archive, "/opt/run.zip")
    )
    app = modal.App("cutline-nemotron-depth-e13", include_source=False)

    @app.function(
        image=image,
        volumes={"/job": v},
        gpu=["H100", "A100-80GB"],
        cpu=(2, 3),
        memory=(12288, 20480),
        serialized=True,
        block_network=True,
        max_containers=1,
        scaledown_window=2,
        is_generator=True,
        timeout=3420,
    )
    def experiment(args):
        import sys

        sys.path.insert(0, "/opt/run.zip")
        from detection.depth.fit import run

        yield from run("/job", args, v.commit)

    start = time.monotonic()
    history = {"spec": spec, "started": time.time()}
    publish(
        worker=1, depth=0, completed=0, trained=0, received=0, interrupted=0, loaded=0
    )
    try:
        with modal.enable_output(), app.run(environment_name="main"):
            history["app"] = app.app_id
            write(folder / "run.json", history)
            print(history["app"], folder.name, flush=True)
            with (folder / "progress.jsonl").open("a") as fp:
                for msg in experiment.remote_gen(spec):
                    fp.write(
                        json.dumps({"time": time.time(), **msg}, allow_nan=False) + "\n"
                    )
                    fp.flush()
                    numbers = {k: x for k, x in msg.items() if type(x) in (int, float)}
                    if "gpu" in msg:
                        history["gpu"] = msg["gpu"]
                        write(folder / "run.json", history)
                    if "finished" in msg:
                        history["worker"] = msg["finished"]
                        write(folder / "run.json", history)
                        print("Finished", history["worker"]["seconds"], flush=True)
                    elif (
                        "batch" not in msg
                        or msg["batch"] in (0, 1, msg["batches"])
                        or msg["batch"] % 200 == 0
                    ):
                        print(msg, flush=True)
                    if "done" in numbers:
                        for suffix in ("done", "total", "loss", "epoch", "batch"):
                            if suffix in numbers:
                                numbers["l" + str(msg["depth"]) + "_" + suffix] = msg[
                                    suffix
                                ]
                    if numbers:
                        publish(**numbers)
        history["wallTime"] = time.monotonic() - start
        assert "worker" in history
        write(folder / "run.json", history)
    except BaseException:
        publish(interrupted=1)
        raise
    retrieve()


def expected():
    return {
        f"d{d:02d}-e{e:02d}": [
            f"d{d:02d}-e{e:02d}-{item}.npz"
            for item in (["head"] + [f"layer{i:02d}" for i in range(1, d + 1)])
        ]
        for d in DEPTHS
        for e in SNAPS
    }


def retrieve(early=False):
    v = volume()
    folder = bundle().parent
    history = read(folder / "run.json")
    prefix = folder.name + "/"
    spec = history["spec"]
    assert spec["folder"] == folder.name and spec["recipe"] == sha(
        folder / "worker.zip"
    )
    file = "checkpoints.json" if early else "worker.json"
    worker = json.loads(b"".join(v.read_file("/" + prefix + file)))
    assert worker["spec"] == spec and worker["seed"] == SEED
    tags = set(worker["changes"])
    names = set(worker["weights"])
    expected_files = expected()
    assert tags and tags <= set(expected_files)
    assert names == {m for t in tags for m in expected_files[t]}
    for t in tags:
        changes = worker["changes"][t]
        assert len(changes) == int(t[1:3]) and min(changes) > 0
    if not early:
        assert (
            tags == set(expected_files)
            and len(worker["epochs"]) == 48
            and len(names) == 92
        )
        if "worker" not in history:
            history["worker"] = worker
            write(folder / "run.json", history)
        assert history["worker"] == worker
    listing = files(v)
    total = sum(listing[prefix + k] for k in names)
    received = 0
    mirror = {}
    for tag in sorted(tags, reverse=True):
        for name in expected_files[tag]:
            path = folder / name
            h = worker["weights"][name]
            if not path.exists() or sha(path) != h:
                tmp = path.with_suffix(".early" if early else ".incoming")
                for i in range(4):
                    try:
                        with tmp.open("wb") as f:
                            for block in v.read_file("/" + prefix + name):
                                f.write(block)
                        assert (
                            tmp.stat().st_size == listing[prefix + name]
                            and sha(tmp) == h
                        )
                        tmp.replace(path)
                        break
                    except Exception:
                        if i == 3:
                            raise
                        time.sleep(2)
            mirror[name] = h
            received += path.stat().st_size
            if not early:
                publish(returned=received, return_total=total)
        print(
            tag,
            len(mirror),
            "files verified",
            round(received / 1e6, 1),
            "MB",
            flush=True,
        )
        receipt = ROOT / (tag + ".json")
        rec = {
            "folder": folder.name,
            "recipe": spec["recipe"],
            "changes": worker["changes"][tag],
            "weights": {m: mirror[m] for m in expected_files[tag]},
        }
        if receipt.exists():
            assert rec == read(receipt)
        else:
            write(receipt, rec)
    if early:
        return
    for file in ("worker.json", "checkpoints.json"):
        path = folder / file
        path.write_bytes(b"".join(v.read_file("/" + prefix + file)))
        assert read(path)["weights"] == worker["weights"]
        mirror[file] = sha(path)
    assert read(folder / "worker.json") == worker
    write(folder / "local.json", mirror)
    write(
        ROOT / "run.json",
        {
            "folder": folder.name,
            "receipt": sha(folder / "run.json"),
            "hashes": sha(folder / "local.json"),
        },
    )
    publish(trained=1, received=1, interrupted=0)


def cleanup():
    folder = bundle().parent
    rec = read(ROOT / "run.json")
    assert rec == {
        "folder": folder.name,
        "receipt": sha(folder / "run.json"),
        "hashes": sha(folder / "local.json"),
    }
    assert read(folder / "run.json")["worker"] == read(folder / "worker.json")
    mirror = read(folder / "local.json")
    assert set(mirror) == {name for f in expected().values() for name in f} | {
        "worker.json",
        "checkpoints.json",
    }
    staged = {n: p.stat().st_size for n, p in sources()}
    for name, h in mirror.items():
        path = folder / name
        assert not path.is_symlink() and sha(path) == h
        staged[folder.name + "/" + name] = path.stat().st_size
    v = volume()
    actual = {}
    for entry in v.listdir("/", recursive=True):
        key = entry.path.strip("/")
        if entry.type.name == "DIRECTORY" and key in {"", "train", folder.name}:
            continue
        assert entry.type.name == "FILE" and key not in actual
        actual[key] = entry.size
    assert actual == staged
    modal.Volume.objects.delete(VOLUME, environment_name="main")
    RECEIPT.replace(ROOT / "removed.json")
    print(
        "Verified local copies of all", len(staged), "files. Temporary volume removed."
    )
    publish(cleaned=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    ops = {
        "upload": upload,
        "bundle": lambda: print(bundle()),
        "train": train,
        "get": retrieve,
        "early": lambda: retrieve(True),
        "cleanup": cleanup,
    }
    p.add_argument("mode", choices=ops)
    ops[p.parse_args().mode]()
