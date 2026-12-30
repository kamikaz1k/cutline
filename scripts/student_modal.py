"""Single-worker E02 training. Invoke only with approval for this specific upload."""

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

ROOT = Path("artifacts/detection/student")
INDEX = ROOT / "training.json"
BASE = Path("models/detection/earlybird-pilot/speech-05.npz")
RECEIPT = ROOT / "volume.json"
VOLUME = "cutline-student-e02-8f0df50dcfbc"
WEIGHT_SHA = "ca977dac61237e26dde10096cf60edd42e3a6d7c68045eb77ba7df9d19a14129"
SPLIT_SHA = "29751e74f9c4549764e2f9bdf7524ad1e838f1889091427f4c7547e98ba0eee8"
VARIANTS = ("labels", "original", "rapid", "both", "features")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(**kw):
    assert all(type(x) in (int, float) for x in kw.values())
    send(
        {"evaluation": {"kd_" + k: v for k, v in dict(kw, updated=time.time()).items()}},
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


def sources():
    """Publish an explicit, hash-pinned list. Exclude all source manifests and evaluation data."""
    assert not INDEX.is_symlink() and not BASE.is_symlink() and sha(BASE) == WEIGHT_SHA
    doc = read(INDEX)
    assert set(doc) == {"split", "manifest", "base", "reference", "parts"}
    assert doc["split"] == "train" and doc["manifest"] == SPLIT_SHA and doc["base"] == WEIGHT_SHA
    assert len(doc["parts"]) == 121
    records = [("train/speech.npz", BASE), ("train/index.json", INDEX)]
    for i, part in enumerate(doc["parts"]):
        assert set(part) == {"front", "original", "rapid"}
        group = [(key, f"{key}-{i:03d}.npz", part[key]) for key in ("front","original","rapid")]
        if i == 0:
            group.append(("front","reference.npz", doc["reference"]))
        for key, file, rec in group:
            p = ROOT / ("train-"+key) / file
            assert not p.is_symlink() and p.resolve().parent == PROJECT / ROOT / ("train-"+key)
            assert rec == dict(file=file, size=p.stat().st_size, sha256=sha(p))
            records.append(("train/" + file, p))
    assert len(records) == 366
    return records


def upload():
    records = sources()
    v = volume(True)
    begin = time.monotonic()
    ready = files(v)
    wanted = {key: p.stat().st_size for key, p in records}
    assert all(k in wanted and n==wanted[k] for k,n in ready.items())
    items = [(key,p) for key,p in records if key not in ready]
    total = sum(wanted.values())
    done = sum(ready.values())
    publish(transfer=1, waiting=0, sent=done, bytes=total)
    for pos in range(0,len(items),6):
        pending = items[pos:pos+6]
        with v.batch_upload() as batch:
            for key, p in pending:
                batch.put_file(p, "/" + key)
        done += sum(p.stat().st_size for _,p in pending)
        print(len(ready)+pos+len(pending),"files",round(done/1e6,1),"MB",
              round(time.monotonic()-begin,1),"s",flush=True)
        publish(sent=done, bytes=total)
    assert files(v) == wanted and done == total
    save(ROOT / "transfer.json", {"sha":sha(INDEX), "seconds":time.monotonic()-begin,
         "bytes":done,"files":len(wanted),"resumed":len(ready)})
    publish(transfer=2, sent=done, bytes=total)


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
        "student/__init__.py",
        "student/model.py",
        "student/fit.py",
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
    archive = bundle()
    folder = archive.parent
    spec = {
        "folder": folder.name,
        "recipe": sha(archive),
        "index": sha(INDEX),
        "manifest": SPLIT_SHA,
        "base": WEIGHT_SHA,
    }
    if (folder / "run.json").exists() or (ROOT / "run.json").exists():
        raise ValueError("Run exists. Use get to recover the recorded result.")
    v = volume()
    remote = files(v)
    assert remote == {p: f.stat().st_size for p,f in sources()}
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install("numpy==2.2.6", "torch==2.8.0")
        .add_local_file(archive, "/opt/run.zip")
    )
    app = modal.App("cutline-student-e02", include_source=False)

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
        timeout=3450,
    )
    def experiment(args):
        import sys

        sys.path.insert(0, "/opt/run.zip")
        from detection.student.fit import run

        yield from run("/job", args, v.commit)

    start = time.monotonic()
    history = {"spec": spec, "started": time.time()}
    publish(
        worker=1, variant=0, running=1,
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


def expected():
    return {f"{name}-{key}.npz" for name in VARIANTS
            for key in ("4-head","6-head","6-speech")}


def retrieve(early=False):
    v = volume()
    folder = bundle().parent
    history = read(folder / "run.json")
    spec = history["spec"]
    assert spec["folder"] == folder.name and spec["recipe"] == sha(folder / "worker.zip")
    assert spec["index"] == sha(INDEX)
    pending = files(v)
    prefix = folder.name + "/"
    filename = "checkpoint.json" if early else "worker.json"
    raw = b"".join(v.read_file("/" + prefix + filename))
    rec = json.loads(raw)
    assert rec["spec"] == spec and rec["seed"] == 71209
    names = set(rec["weights"])
    assert names and names <= expected()
    if not early:
        assert names == expected() and len(rec["epochs"]) == 6 * len(VARIANTS)
        assert all(len(rec["changes"][key]) == 6 and min(rec["changes"][key]) > 0 for key in VARIANTS)
        if "worker" not in history:
            history["worker"] = rec
            history["gpu"] = rec["gpu"]
            save(folder / "run.json", history)
        assert history["worker"] == rec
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
    for filename in ("worker.json", "checkpoint.json"):
        path = folder / filename
        path.write_bytes(b"".join(v.read_file("/" + prefix + filename)))
        assert read(path)["weights"] == rec["weights"]
        hashes[filename] = sha(path)
    assert read(folder / "worker.json") == rec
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
    assert set(mirror) == expected() | {"worker.json", "checkpoint.json"}
    original = {remote: local.stat().st_size for remote, local in sources()}
    assert len(original) == 366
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
