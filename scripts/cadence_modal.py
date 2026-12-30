"""Single-worker private experiment. Upload only verified train features and public weights."""

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from matchbox.podcast_report import publish as send
from matchbox.podcast_report import write as save

if Path.cwd() != PROJECT or not __debug__:
    raise SystemExit("Run from project root with checks enabled")

ROOT = Path("artifacts/detection/cadence20")
SOURCE = ROOT / "train"
INDEX = SOURCE / "index.json"
BASE = Path("models/detection/nemotron-3.5-asr-streaming-0.6b/model.safetensors")
OLD = ROOT.parent / "nemotron-finetune/train"
RECEIPT = ROOT / "volume.json"
VOLUME = "cutline-cadence20-10795ab1ff03"
WEIGHT_SHA = "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5"
SPLIT_SHA = "29751e74f9c4549764e2f9bdf7524ad1e838f1889091427f4c7547e98ba0eee8"
LINEAGE = {
    "split": "train",
    "prev": "570a95cbdfbd037cde15de7cd01887bc263ce4f2d649b174ce512d323225bb00",
    "front": "10795ab1ff0383377b76b2cb8b74d77329176468e1348c34cae52864e8057725",
    "source": "c563eb96f0f7daf887b69bec9aa80d41b9d90d86c94cca83a4c8f8a2dd14c5e1",
    "schema": 1,
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(**kw):
    assert all(type(x) in (int, float) for x in kw.values())
    send(
        {"evaluation": {"c20_" + k: v for k, v in dict(kw, updated=time.time()).items()}},
        merge="evaluation",
    )


def volume(create=False):
    if (ROOT / "removed.json").exists():
        raise ValueError("This staging volume was already removed")
    fresh = not RECEIPT.exists()
    if fresh:
        if not create:
            raise RuntimeError("No private staging receipt")
        modal.Volume.objects.create(VOLUME, version=1, environment_name="main")
    v = modal.Volume.from_name(VOLUME, environment_name="main")
    v.hydrate()
    stamp = {"name": VOLUME, "id": v.object_id, "train": SPLIT_SHA}
    if fresh:
        save(RECEIPT, stamp)
    assert stamp == read(RECEIPT)
    return v


def files(v):
    return {
        e.path.strip("/"): e.size for e in v.listdir("/", recursive=True) if e.type.name == "FILE"
    }


def await_local(p):
    begin = time.monotonic()
    while not p.exists() and time.monotonic() - begin < 1800:
        time.sleep(3)
    if not p.is_file() or p.is_symlink():
        raise ValueError(p)


def sources():
    assert sha(Path("detection/cadence/prepare.py")) == LINEAGE["source"]
    assert sha(Path("detection/cadence/front.py")) == LINEAGE["front"]
    assert sha(OLD / "index.json") == LINEAGE["prev"]
    old = read(OLD / "index.json")
    assert old["manifest"] == SPLIT_SHA and old["model"] == WEIGHT_SHA
    assert not BASE.is_symlink() and sha(BASE) == WEIGHT_SHA
    yield [("base.safetensors", BASE)]
    reference = OLD / "reference.npz"
    assert not reference.is_symlink() and sha(reference) == old["parts"][0]["sha256"]
    yield [("train/reference.npz", reference)]
    parts = []
    for begin in range(0, 121, 4):
        group = []
        for j in range(begin, min(121, begin + 4)):
            p = SOURCE / f"prefix-{j:03d}.npz"
            h = p.with_suffix(".json")
            await_local(h)
            meta = read(h)
            assert meta["input"] == LINEAGE and meta["file"] == p.name
            assert p.resolve().parent == SOURCE.absolute() and not p.is_symlink()
            assert sha(p) == meta["sha256"] and p.stat().st_size == meta["size"]
            with zipfile.ZipFile(p) as archive:
                assert sorted(archive.namelist()) == [
                    "events.npy",
                    "kind.npy",
                    "lengths.npy",
                    "q.npy",
                    "s.npy",
                ]
            parts.append(meta)
            group.append(("train/" + p.name, p))
        yield group
    await_local(INDEX)
    index = read(INDEX)
    assert index["input"] == LINEAGE and index["parts"] == parts
    assert index["manifest"] == SPLIT_SHA and index["model"] == WEIGHT_SHA
    assert (index["clips"], index["frames"], index["events"]) == (30768, 7560496, 8268)
    assert set(index) == {
        "input",
        "parts",
        "model",
        "manifest",
        "clips",
        "frames",
        "events",
        "source",
        "license",
        "transform",
    }
    assert index["source"] == old["source"] and index["license"] == old["license"]
    yield [("train/index.json", INDEX)]


def upload():
    v = volume(True)
    begin = time.monotonic()
    ready = files(v)
    assert all(p.startswith("train/") or p == "base.safetensors" for p in ready)
    total = BASE.stat().st_size + 7560496 * 1088 + 3_000_000
    publish(upload=1, transferred=0, bytes=total)
    wanted = {}
    for group in sources():
        pending = []
        for key, p in group:
            wanted[key] = p.stat().st_size
            if key in ready:
                assert ready[key] == wanted[key]
            else:
                pending.append((key, p))
        if pending:
            with v.batch_upload() as batch:
                for key, p in pending:
                    batch.put_file(p, "/" + key)
        done = sum(wanted.values())
        print(
            len(wanted),
            "files",
            round(done / 1e6, 1),
            "MB",
            round(time.monotonic() - begin, 1),
            "s",
            flush=True,
        )
        publish(upload=1, transferred=done, bytes=max(total, done))
    assert files(v) == wanted and len(wanted) == 124
    save(
        ROOT / "transfer.json",
        {
            "sha": sha(INDEX),
            "seconds": time.monotonic() - begin,
            "bytes": done,
            "files": len(wanted),
            "resumed": len(ready),
        },
    )
    publish(upload=2, bytes=done, transferred=done)


def bundle():
    import io

    archive = io.BytesIO()
    sources = [
        "__init__.py",
        "head.py",
        "nemotune/__init__.py",
        "nemotune/task.py",
        "nemotune/fit.py",
        "nemotune/encoder.py",
        "cadence/__init__.py",
        "cadence/task.py",
        "cadence/fit.py",
    ]
    with zipfile.ZipFile(archive, "w") as z:
        for rel in sources:
            path = Path("detection") / rel
            assert path.is_file() and not path.is_symlink() and path.stat().st_size < 40000
            z.writestr(zipfile.ZipInfo(str(path), (2026, 12, 29, 0, 0, 0)), path.read_bytes())
    data = archive.getvalue()
    h = hashlib.sha256(data).hexdigest()
    folder = ROOT / ("run-" + h[:14])
    folder.mkdir(exist_ok=True)
    path = folder / "worker.zip"
    if not path.exists():
        path.write_bytes(data)
    assert sha(path) == h
    return path


def remote_run():
    assert read(ROOT / "transfer.json")["sha"] == sha(INDEX)
    assert sha(OLD / "index.json") == LINEAGE["prev"]
    archive = bundle()
    folder = archive.parent
    spec = {
        "folder": folder.name,
        "recipe": sha(archive),
        "index": sha(INDEX),
        "manifest": SPLIT_SHA,
        "base": WEIGHT_SHA,
        "ref": read(OLD / "index.json")["parts"][0]["sha256"],
    }
    if (folder / "run.json").exists() or (ROOT / "run.json").exists():
        raise ValueError("Run exists. Use get to recover the recorded result.")
    v = volume()
    remote = files(v)
    assert len(remote) == 124 and all(
        k.startswith("train/") or k == "base.safetensors" for k in remote
    )
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install("numpy==2.2.6", "torch==2.8.0")
        .add_local_file(archive, "/opt/run.zip")
    )
    app = modal.App("cutline-20ms", include_source=False)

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
        timeout=2700,
    )
    def experiment(args):
        import sys

        sys.path.insert(0, "/opt/run.zip")
        from detection.cadence.fit import run

        yield from run("/job", args, v.commit)

    start = time.monotonic()
    history = {"spec": spec, "started": time.time()}
    publish(
        running=1,
        trained=0,
        received=0,
        online=0,
        verified=0,
        interrupted=0,
        phase=0,
        cache=0,
        cache_total=0,
    )
    try:
        with modal.enable_output(), app.run(environment_name="main"):
            history["app"] = app.app_id
            save(folder / "run.json", history)
            print(history["app"], folder.name, flush=True)
            with (folder / "progress.jsonl").open("a") as fp:
                for msg in experiment.remote_gen(spec):
                    fp.write(json.dumps({"time": time.time(), **msg}, allow_nan=False) + "\n")
                    fp.flush()
                    numbers = {k: x for k, x in msg.items() if type(x) in (int, float)}
                    if "gpu" in msg:
                        history["gpu"] = msg["gpu"]
                        for kind in ("H100", "H200", "A100"):
                            numbers[kind.lower()] = int(kind in msg["gpu"])
                    if "finished" in msg:
                        history["worker"] = msg["finished"]
                        save(folder / "run.json", history)
                        print("Training complete", history["worker"]["seconds"], flush=True)
                    elif (
                        "batch" not in msg
                        or msg["batch"] in (1, msg["batches"])
                        or msg["batch"] % 100 == 0
                    ):
                        print(msg, flush=True)
                    if numbers:
                        publish(**numbers)
        history["wallTime"] = time.monotonic() - start
        assert "worker" in history
        save(folder / "run.json", history)
    except BaseException:
        publish(interrupted=1)
        raise
    retrieve()


def expected(names):
    return {k + "-head.npz" for k in names} | {
        f"{k}-layer{i:02d}.npz" for k in names for i in range(1, 25)
    }


def retrieve(early=False):
    v = volume()
    folder = bundle().parent
    history = read(folder / "run.json")
    spec = history["spec"]
    assert (
        spec["folder"] == folder.name
        and spec["recipe"] == sha(folder / "worker.zip")
        and spec["index"] == sha(INDEX)
    )
    pending = files(v)
    prefix = folder.name + "/"
    rec = json.loads(b"".join(v.read_file("/" + prefix + "worker.json")))
    assert rec["spec"] == spec and rec["encoder"] == 604545024
    names = expected(["step8"] if early else ["step8", "step12"])
    if early:
        assert names <= set(rec["weights"])
    else:
        assert names == set(rec["weights"]) and "seconds" in rec and len(rec["epochs"]) == 12
        if "worker" not in history:
            history["worker"] = rec
            history["gpu"] = rec["gpu"]
            save(folder / "run.json", history)
        assert history["worker"] == rec
    for key in ("step8",) if early else ("step8", "step12"):
        assert len(rec["changes"][key]) == 24 and min(rec["changes"][key]) > 0
    total = sum(pending[prefix + name] for name in names)
    progress = 0
    hashes = {}
    for j, name in enumerate(sorted(names), 1):
        path = folder / name
        want = rec["weights"][name]
        if not path.exists() or sha(path) != want:
            temp = path.with_suffix(".partial" if early else ".incoming")
            for attempt in range(4):
                try:
                    with temp.open("wb") as f:
                        for block in v.read_file("/" + prefix + name):
                            f.write(block)
                    assert temp.stat().st_size == pending[prefix + name] and sha(temp) == want
                    temp.replace(path)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2)
        hashes[name] = want
        progress += path.stat().st_size
        if j % 5 == 0:
            print("Verified", j, len(names), round(progress / 1e6, 1), "MB", flush=True)
        if early:
            publish(earlyfiles=j)
        else:
            publish(returned=progress, return_total=total)
    if early:
        save(folder / "early.json", rec)
        save(ROOT / "early.json", {"folder": folder.name, "receipt": sha(folder / "early.json")})
        return
    path = folder / "worker.json"
    path.write_bytes(b"".join(v.read_file("/" + prefix + "worker.json")))
    assert read(path) == rec
    hashes["worker.json"] = sha(path)
    save(folder / "local.json", hashes)
    save(
        ROOT / "run.json",
        {
            "folder": folder.name,
            "receipt": sha(folder / "run.json"),
            "hashes": sha(folder / "local.json"),
        },
    )
    publish(trained=1, received=1, running=0, interrupted=0)


def cleanup():
    receipt = read(ROOT / "run.json")
    folder = bundle().parent
    assert folder.name == receipt["folder"] and sha(folder / "run.json") == receipt["receipt"]
    assert sha(folder / "local.json") == receipt["hashes"]
    history = read(folder / "run.json")
    assert history["worker"] == read(folder / "worker.json") and history["spec"]["index"] == sha(
        INDEX
    )
    mirror = read(folder / "local.json")
    assert set(mirror) == expected(["step8", "step12"]) | {"worker.json"}
    original = {remote: local.stat().st_size for group in sources() for remote, local in group}
    assert len(original) == 124
    for name, h in mirror.items():
        path = folder / name
        assert not path.is_symlink() and sha(path) == h
        original[folder.name + "/" + name] = path.stat().st_size
    v = volume()
    actual = {}
    for entry in v.listdir("/", recursive=True):
        key = entry.path.strip("/")
        if entry.type.name == "DIRECTORY" and key in {"", "train", folder.name}:
            continue
        assert entry.type.name == "FILE" and key not in actual
        actual[key] = entry.size
    assert actual == original
    modal.Volume.objects.delete(VOLUME, environment_name="main")
    RECEIPT.replace(ROOT / "removed.json")
    print(len(actual), "staged files verified locally. Private staging removed.")
    publish(cleaned=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["upload", "bundle", "train", "early", "get", "cleanup"])
    args = p.parse_args()
    if args.mode == "upload":
        upload()
    if args.mode == "bundle":
        print(bundle())
    if args.mode == "train":
        remote_run()
    if args.mode == "early":
        retrieve(True)
    if args.mode == "get":
        retrieve()
    if args.mode == "cleanup":
        cleanup()
