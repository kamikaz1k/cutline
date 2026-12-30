"""Private, temporary Modal staging for a single Nemotron encoder worker."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from matchbox.podcast_report import publish as record
from matchbox.podcast_report import write as save

ROOT = Path("artifacts/detection/nemotron-finetune")
TRAIN = ROOT / "train"
INDEX = TRAIN / "index.json"
ORIGINAL = Path("models/detection/nemotron-3.5-asr-streaming-0.6b/model.safetensors")
MODEL_SHA = "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5"
TRAIN_SHA = "29751e74f9c4549764e2f9bdf7524ad1e838f1889091427f4c7547e98ba0eee8"
VOLUME = "cutline-nemotune-" + TRAIN_SHA[:12]
RECEIPT = ROOT / "private-volume.json"
if Path.cwd() != PROJECT or not __debug__:
    raise SystemExit("Run from project root with checks enabled")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(**values):
    assert all(type(x) in (int, float) for x in values.values())
    record(
        {"evaluation": {"tune_" + k: v for k, v in dict(values, updated=time.time()).items()}},
        merge="evaluation",
    )


def volume(create=False):
    fresh = not RECEIPT.is_file()
    if fresh:
        if not create:
            raise RuntimeError("Training staging missing")
        modal.Volume.objects.create(VOLUME, version=1, environment_name="main")
    v = modal.Volume.from_name(VOLUME, environment_name="main")
    v.hydrate()
    identity = {"name": VOLUME, "id": v.object_id, "train": TRAIN_SHA}
    if fresh:
        save(RECEIPT, identity)
    assert identity == read(RECEIPT)
    return v


def files(v):
    return {
        f.path.strip("/"): f.size for f in v.listdir("/", recursive=True) if f.type.name == "FILE"
    }


def sources():
    assert not ORIGINAL.is_symlink() and sha(ORIGINAL) == MODEL_SHA
    yield [("base.safetensors", ORIGINAL)]
    ref = TRAIN / "reference.npz"
    assert not ref.is_symlink() and ref.stat().st_size < 5_000_000
    yield [("train/reference.npz", ref)]
    parts = []
    for start in range(0, 121, 5):
        batch = []
        for i in range(start, min(121, start + 5)):
            p = TRAIN / f"prefix-{i:03d}.npz"
            since = time.monotonic()
            h = p.with_suffix(".json")
            while not h.is_file() and time.monotonic() - since < 900:
                time.sleep(2)
            meta = read(h)
            assert meta["input"] == {
                "split": "train",
                "offset": i * 256,
                "model": MODEL_SHA,
                "manifest": TRAIN_SHA,
                "schema": 1,
            }
            assert not p.is_symlink() and sha(p) == meta["sha"]
            parts.append({"file": p.name, "size": p.stat().st_size, "sha256": meta["sha"]})
            batch.append(("train/" + p.name, p))
        yield batch
    since = time.monotonic()
    while not INDEX.is_file() and time.monotonic() - since < 180:
        time.sleep(1)
    idx = read(INDEX)
    assert idx["split"] == "train" and idx["model"] == MODEL_SHA and idx["manifest"] == TRAIN_SHA
    assert (idx["clips"], idx["ticks"], idx["events"]) == (30768, 1890124, 8268)
    assert idx["parts"] == [
        {"file": ref.name, "size": ref.stat().st_size, "sha256": sha(ref)},
        *parts,
    ]
    yield [("train/index.json", INDEX)]


def upload():
    v = volume(create=True)
    ready = files(v)
    begin = time.monotonic()
    known = {}
    total = ORIGINAL.stat().st_size + 1890124 * 2048 + 3_000_000
    publish(upload=1, transferred=0, bytes=total)
    for group in sources():
        todo = []
        for remote, local in group:
            known[remote] = local.stat().st_size
            if remote in ready:
                assert ready[remote] == known[remote]
            else:
                todo.append((remote, local))
        if todo:
            with v.batch_upload() as batch:
                for remote, local in todo:
                    batch.put_file(local, "/" + remote)
        done = sum(known.values())
        print(
            len(known),
            "files",
            round(done * 1e-6, 2),
            "MB",
            round(time.monotonic() - begin, 1),
            "s",
            flush=True,
        )
        publish(transferred=done, bytes=max(total, done))
    assert known == files(v)
    save(
        ROOT / "transfer.json",
        {
            "index": sha(INDEX),
            "files": len(known),
            "seconds": time.monotonic() - begin,
            "total": done,
        },
    )
    publish(upload=2, transferred=done, bytes=done)


INDEX_SHA = "570a95cbdfbd037cde15de7cd01887bc263ce4f2d649b174ce512d323225bb00"


def bundle():
    import io
    import zipfile

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as z:
        for name in (
            "__init__.py",
            "head.py",
            "nemotune/__init__.py",
            "nemotune/encoder.py",
            "nemotune/task.py",
            "nemotune/fit.py",
        ):
            p = Path("detection") / name
            assert p.is_file() and not p.is_symlink() and p.stat().st_size < 50000
            z.writestr(zipfile.ZipInfo(str(p), (2026, 12, 28, 0, 0, 0)), p.read_bytes())
    data = output.getvalue()
    recipe = hashlib.sha256(data).hexdigest()
    folder = "run-" + recipe[:14]
    local = ROOT / folder
    local.mkdir(exist_ok=True)
    archive = local / "worker.zip"
    if not archive.exists():
        archive.write_bytes(data)
    assert sha(archive) == recipe
    return archive, {
        "folder": folder,
        "recipe": recipe,
        "manifest": TRAIN_SHA,
        "index": INDEX_SHA,
        "base": MODEL_SHA,
    }


def remote_run():
    assert sha(INDEX) == INDEX_SHA == read(ROOT / "transfer.json")["index"]
    archive, spec = bundle()
    folder = archive.parent
    receipt = folder / "run.json"
    if receipt.exists():
        raise ValueError("Run already submitted. Use get to recover results.")
    v = volume()
    assert not any(k.startswith(spec["folder"] + "/") for k in files(v))
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install("numpy==2.2.6", "torch==2.8.0")
        .add_local_file(archive, "/opt/run.zip")
    )
    app = modal.App("cutline-nemotron-encoder", include_source=False)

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
        timeout=2400,
    )
    def experiment(args):
        import sys

        sys.path.insert(0, "/opt/run.zip")
        from detection.nemotune.fit import run

        yield from run("/job", args, v.commit)

    begin = time.monotonic()
    history = {"spec": spec, "started": time.time()}
    publish(
        interrupted=0,
        running=1,
        verified=0,
        phase=0,
        online=0,
        trained=0,
        received=0,
        cache=0,
        cache_total=0,
    )
    try:
        with modal.enable_output(), app.run(environment_name="main"):
            history["app"] = app.app_id
            save(receipt, history)
            print(history["app"], spec["folder"], flush=True)
            with (folder / "progress.jsonl").open("a") as fp:
                for msg in experiment.remote_gen(spec):
                    fp.write(json.dumps({"time": time.time(), **msg}, allow_nan=False) + "\n")
                    fp.flush()
                    nums = {k: v for k, v in msg.items() if type(v) in (int, float)}
                    if "gpu" in msg:
                        history["gpu"] = msg["gpu"]
                        nums.update(
                            h100=int("H100" in msg["gpu"]),
                            h200=int("H200" in msg["gpu"]),
                            a100=int("A100" in msg["gpu"]),
                        )
                    if "finished" in msg:
                        history["worker"] = msg["finished"]
                        print("Training complete", history["worker"]["seconds"], flush=True)
                    elif (
                        "batch" not in msg
                        or msg["batch"] in (0, 1, msg["batches"])
                        or msg["batch"] % 100 == 0
                    ):
                        print(msg, flush=True)
                    if nums:
                        publish(**nums)
        history["seconds"] = time.monotonic() - begin
        assert "worker" in history
        save(receipt, history)
    except BaseException:
        publish(interrupted=1)
        raise
    retrieve(spec["folder"])


def run_dir(tag):
    import re

    if not re.fullmatch("run-[0-9a-f]{14}", tag):
        raise ValueError("Expected a receipt folder")
    return ROOT / tag


def retrieve(tag, early=False):
    v = volume()
    folder = run_dir(tag)
    receipt = read(folder / "run.json")
    spec = receipt["spec"]
    assert (
        spec["folder"] == tag
        and spec["recipe"] == sha(folder / "worker.zip")
        and spec["index"] == INDEX_SHA
    )
    pending = files(v)

    def fetch(name, want=None):
        assert Path(name).name == name
        dst = folder / name
        remote = tag + "/" + name
        if not dst.exists() or not want or sha(dst) != want:
            for retry in range(3):
                tmp = dst.with_suffix(".early" if early else ".incoming")
                try:
                    with tmp.open("wb") as f:
                        for block in v.read_file("/" + remote):
                            f.write(block)
                    assert tmp.stat().st_size == pending[remote] and (not want or sha(tmp) == want)
                    tmp.replace(dst)
                    break
                except Exception:
                    if retry == 2:
                        raise
                    time.sleep(2)
        return sha(dst)

    if early:
        first = json.loads(b"".join(v.read_file("/" + tag + "/worker.json")))
        assert first["spec"] == spec and first["encoder"] == 604545024
        wanted = {"frozen8-head.npz", "frozen12-head.npz", "tuned8-head.npz"}
        wanted |= {f"tuned8-layer{i:02d}.npz" for i in range(1, 25)}
        assert wanted <= set(first["weights"]) and len(first["changes"]["tuned8"]) == 24
        assert min(first["changes"]["tuned8"]) > 0
        for j, name in enumerate(sorted(wanted), 1):
            assert fetch(name, first["weights"][name]) == first["weights"][name]
            publish(early_files=j)
            if j % 4 == 0 or j == len(wanted):
                print("Early download", j, len(wanted), flush=True)
        save(folder / "early.json", first)
        save(ROOT / "early.json", {"folder": tag, "receipt": sha(folder / "early.json")})
        return
    hashes = {"worker.json": fetch("worker.json")}
    rec = read(folder / "worker.json")
    assert rec["spec"] == spec and rec == receipt["worker"] and rec["encoder"] == 604545024
    names = {s + str(e) + "-head.npz" for e in (8, 12) for s in ("tuned", "frozen")}
    names |= {f"tuned{e}-layer{i:02d}.npz" for e in (8, 12) for i in range(1, 25)}
    assert set(rec["weights"]) == names
    total = sum(pending[tag + "/" + name] for name in names)
    done = 0
    for j, name in enumerate(sorted(names), 1):
        hashes[name] = fetch(name, rec["weights"][name])
        done += pending[tag + "/" + name]
        publish(returned=done, return_total=total)
        if j % 5 == 0 or j == len(names):
            print("Verified", j, len(names), round(done / 1e6, 2), "MB", flush=True)
    assert all(k[len(tag) + 1 :] in hashes for k in pending if k.startswith(tag + "/"))
    save(folder / "local.json", hashes)
    save(
        ROOT / "run.json",
        {"folder": tag, "receipt": sha(folder / "run.json"), "hashes": sha(folder / "local.json")},
    )
    publish(received=1)


def cleanup():
    """Remove exactly this volume only after every staged file has a verified local copy."""
    info = read(ROOT / "run.json")
    tag = info["folder"]
    folder = run_dir(tag)
    assert sha(INDEX) == INDEX_SHA and sha(folder / "run.json") == info["receipt"]
    assert sha(folder / "local.json") == info["hashes"]
    mirror = read(folder / "local.json")
    assert read(folder / "worker.json") == read(folder / "run.json")["worker"]
    expected = {remote: local.stat().st_size for group in sources() for remote, local in group}
    assert len(expected) == 124 and len(mirror) == 53
    for name, checksum in mirror.items():
        path = folder / name
        assert Path(name).name == name and not path.is_symlink() and sha(path) == checksum
        expected[tag + "/" + name] = path.stat().st_size
    v = volume()
    actual = {}
    for e in v.listdir("/", recursive=True):
        key = e.path.strip("/")
        if e.type.name == "DIRECTORY" and key in {"", tag, "train"}:
            continue
        if e.type.name != "FILE" or key in actual:
            raise ValueError("Unexpected remote entries")
        actual[key] = e.size
    assert actual == expected
    modal.Volume.objects.delete(VOLUME, environment_name="main")
    RECEIPT.replace(ROOT / "staging-removed.json")
    print(len(expected), "files matched. Removed private staging, retained all local copies.")
    publish(cleaned=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["upload", "bundle", "train", "get", "early", "cleanup"])
    parser.add_argument("--run")
    a = parser.parse_args()
    if a.mode == "upload":
        upload()
    if a.mode == "bundle":
        print(bundle()[1])
    if a.mode == "train":
        remote_run()
    if a.mode == "get":
        retrieve(a.run)
    if a.mode == "early":
        retrieve(a.run, early=True)
    if a.mode == "cleanup":
        cleanup()
