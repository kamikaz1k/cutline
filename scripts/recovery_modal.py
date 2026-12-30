"""Private one-worker Modal experiments. No deployments, endpoints or scheduled runs."""

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detection.recovery.common import OUT, PILOT, publish

if Path.cwd() != ROOT:
    raise SystemExit("Run from the project root")

PRECHECK = PILOT / "cutline-torch-check.zip"
PREFLIGHT_SHA = "21164221337331d5662cacb40855572f266e62506330ced9542cb5d36d946017"
TRAIN_INDEX = "28aa27e63fd3fe1fbe8f374fdf274292f9b6c27a02b59bbfb973a9bd639728ba"
VOLUME = "cutline-tmp-" + TRAIN_INDEX[:14]
TRAIN = OUT / "train"
PROBE = OUT / "probe"
LAYERS_INDEX = "4f8e6a1741c0df3501f1d843ac016ba9272b9a43df9a4a2d09fc64e2ed5c0b52"
RECEIPT = OUT / "private-volume.json"


def sha(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(file, data):
    tmp = file.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def image_for(device):
    image = modal.Image.debian_slim(python_version="3.11")
    if device == "cpu":
        return image.uv_pip_install("numpy==2.2.6").uv_pip_install(
            "torch==2.8.0+cpu", extra_index_url="https://download.pytorch.org/whl/cpu"
        )
    return image.uv_pip_install("numpy==2.2.6", "torch==2.8.0")


def resources(device):
    return {
        "gpu": ["L4", "T4", "A10"] if device == "cuda" else None,
        "cpu": (2, 3) if device == "cuda" else (6, 8),
        "memory": (4096, 8192) if device == "cuda" else (12288, 20480),
        "max_containers": 1,
        "retries": 0,
        "scaledown_window": 2,
        "block_network": True,
        "serialized": True,
    }


def preflight(device):
    assert sha(PRECHECK) == PREFLIGHT_SHA
    image = image_for(device).add_local_file(PRECHECK, "/opt/check.zip")
    app = modal.App("cutline-verifier-check", include_source=False)

    settings = resources(device)
    settings.update(cpu=1, memory=2048)

    @app.function(image=image, **settings, timeout=600)
    def check(kind):
        import json
        import subprocess
        import sys
        import time

        import torch

        started = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-I", "/opt/check.zip", "--device", kind, "--batches", "100"],
            text=True,
            stdout=subprocess.PIPE,
            timeout=540,
            check=True,
        )
        result = json.loads(proc.stdout)
        result["elapsed"] = time.monotonic() - started
        result["gpu"] = torch.cuda.get_device_name() if kind == "cuda" else None
        return result

    start = time.monotonic()
    with modal.enable_output(), app.run(environment_name="main"):
        print("Modal app", app.app_id, flush=True)
        result = check.remote(device)
        result["app"] = app.app_id
    result["wall"] = time.monotonic() - start
    assert result["roundTrip"] and result["synthetic"]["batches"] == 100
    assert result["device"] == device
    save(OUT / f"preflight-{device}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    publish(preflight=1, cuda=int(device == "cuda"), checkms=result["synthetic"]["medianMS"])


def checked(device):
    report = json.loads((OUT / f"preflight-{device}.json").read_text())
    assert report["roundTrip"] and report["synthetic"]["batches"] == 100
    assert report["device"] == device
    assert sha(TRAIN / "index.json") == TRAIN_INDEX
    index = json.loads((TRAIN / "index.json").read_text())
    assert index["clips"] == 30768 and index["ticks"] == 1890124 and index["schema"] == 1
    assert len(index["parts"]) == 125
    for j, p in enumerate(index["parts"]):
        assert p["file"] == f"part-{j:03d}.npz.zst"
    return index


def private_volume(create=False):
    if not RECEIPT.exists():
        if not create:
            raise RuntimeError("Upload training features first")
        modal.Volume.objects.create(VOLUME, version=1, environment_name="main")
        vol = modal.Volume.from_name(VOLUME, environment_name="main")
        vol.hydrate()
        save(RECEIPT, {"name": VOLUME, "id": vol.object_id, "index": TRAIN_INDEX})
        return vol
    vol = modal.Volume.from_name(VOLUME, environment_name="main")
    vol.hydrate()
    assert json.loads(RECEIPT.read_text()) == {
        "name": VOLUME,
        "id": vol.object_id,
        "index": TRAIN_INDEX,
    }
    return vol


def uploaded(vol):
    return {f.path.strip("/"): f.size for f in vol.listdir("/", recursive=True)}


def upload(device, layers=False):
    index = checked(device)
    source = PROBE / "train" if layers else TRAIN
    dest = "layers/" if layers else "train/"
    prefix = "probe_" if layers else ""
    expected = LAYERS_INDEX if layers else TRAIN_INDEX
    if layers:
        assert sha(source / "index.json") == expected
        index = json.loads((source / "index.json").read_text())
        assert index["base"] == TRAIN_INDEX and len(index["parts"]) == 125
        assert all(part["file"] == f"layers-{j:03d}.zst" for j, part in enumerate(index["parts"]))
        assert sum(part["ticks"] for part in index["parts"]) == 1890124

    def report(**kwargs):
        publish(**{prefix + k: v for k, v in kwargs.items()})

    parts = [
        {
            "file": "index.json",
            "size": (source / "index.json").stat().st_size,
            "sha256": expected,
        },
        *index["parts"],
    ]
    vol = private_volume(create=True)
    ready = uploaded(vol)
    started = time.monotonic()
    total = sum(p["size"] for p in parts)
    done = 0
    report(bytes_total=total, uploaded=0, uploading=1)
    for j in range(0, len(parts), 3):
        group = parts[j : j + 3]
        todo = {}
        for p in group:
            path = source / p["file"]
            assert path.is_file() and not path.is_symlink()
            assert path.stat().st_size == p["size"] and sha(path) == p["sha256"]
            name = dest + p["file"]
            if name in ready:
                assert ready[name] == p["size"]
            else:
                todo[name] = path
        if todo:
            with vol.batch_upload() as batch:
                for name, path in todo.items():
                    batch.put_file(path, "/" + name)
        done += sum(p["size"] for p in group)
        print(
            "Training only",
            j + len(group),
            "/",
            len(parts),
            round(done * 1e-6, 1),
            "MB",
            round(time.monotonic() - started, 1),
            "s",
            flush=True,
        )
        report(uploaded=done)
    ready = uploaded(vol)
    assert all(ready[dest + p["file"]] == p["size"] for p in parts)
    receipt = {
        "bytes": total,
        "index": expected,
        "seconds": time.monotonic() - started,
        "files": len(parts),
    }
    save((PROBE if layers else OUT) / "transfer.json", receipt)
    report(uploaded=total, uploading=0)


def bundle(layers=False):
    paths = [
        Path("detection") / p
        for p in (
            "__init__.py",
            "head.py",
            "bird_head.py",
            "bird_spec.py",
            "recovery/__init__.py",
            "recovery/model.py",
            "recovery/dataset.py",
            "recovery/fit.py",
        )
    ]
    paths.extend([Path("models/detection/earlybird") / s for s in ("LICENSE", "NOTICE")])
    if layers:
        paths.append(Path("detection/recovery/probe_fit.py"))
    dest = (PROBE if layers else OUT) / "worker.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            assert p.is_file() and not p.is_symlink() and p.stat().st_size < 50000
            z.writestr(zipfile.ZipInfo(str(p), (2026, 12, 28, 0, 0, 0)), p.read_bytes())
    return dest, sha(dest)


def execute(device, layers=False):
    checked(device)
    assert json.loads((OUT / "transfer.json").read_text())["index"] == TRAIN_INDEX
    vol = private_volume()
    archive, signature = bundle(layers)
    where = PROBE if layers else OUT
    result = where / (("probe-" if layers else "work-") + signature[:12])
    extra = None
    if layers:
        assert json.loads((PROBE / "transfer.json").read_text())["index"] == LAYERS_INDEX
        base = json.loads((OUT / "training.json").read_text())
        primary = "work-" + base["recipe"][:12]
        score_sha = json.loads((OUT / primary / "local.json").read_text())["out-of-fold.npy"]
        assert sha(OUT / primary / "out-of-fold.npy") == score_sha
        extra = {
            "recipe": signature,
            "index": TRAIN_INDEX,
            "layers": LAYERS_INDEX,
            "folder": primary,
            "oof": score_sha,
        }

    def report(**kwargs):
        publish(**{("probe_" if layers else "") + k: v for k, v in kwargs.items()})

    result.mkdir(exist_ok=True)
    (result / "worker.zip").write_bytes(archive.read_bytes())
    image = (
        image_for(device)
        .uv_pip_install("zstandard==0.23.0")
        .add_local_file(archive, "/opt/fit.zip")
    )
    app = modal.App(
        "cutline-layer-study" if layers else "cutline-earlybird-recovery", include_source=False
    )
    settings = resources(device)
    settings.pop("retries")  # A generator cannot opt into or specify retries.

    @app.function(image=image, volumes={"/job": vol}, **settings, is_generator=True, timeout=4800)
    def remote(kind, index, recipe, probe):
        import sys

        sys.path.insert(0, "/opt/fit.zip")
        if probe:
            from detection.recovery.probe_fit import run_probe

            yield from run_probe("/job", kind, probe, vol.commit)
        else:
            from detection.recovery.fit import run

            yield from run("/job", kind, index, recipe, vol.commit)

    start = time.monotonic()
    report(interrupted=0, trained=0, loading=0, job=0, done=0, complete=0, timing=0)
    receipt = {"device": device, "recipe": signature, "index": TRAIN_INDEX, "started": time.time()}
    try:
        with modal.enable_output(), app.run(environment_name="main"):
            receipt["app"] = app.app_id
            save(where / "training.json", receipt)
            print("Training", app.app_id, signature, flush=True)
            with (result / "progress.jsonl").open("a") as log:
                for msg in remote.remote_gen(device, TRAIN_INDEX, signature, extra):
                    log.write(json.dumps({"clock": time.time(), **msg}, allow_nan=False) + "\n")
                    log.flush()
                    numeric = {k: v for k, v in msg.items() if type(v) in (float, int)}
                    if "worker" in msg:
                        print("Loaded", msg["worker"], flush=True)
                    elif "measured" in msg:
                        print("Timed", msg["measured"], flush=True)
                        times = msg["measured"]["timing"]
                        mac = json.loads((PILOT / "run-04/history.json").read_text())
                        numeric.update(
                            timing=0,
                            measured=1,
                            speed=sum(e["train"] for e in mac[: len(times)])
                            / sum(e["seconds"] for e in times),
                        )
                    elif "completed" in msg:
                        row = msg["completed"]
                        print(
                            "Completed",
                            row["name"],
                            "seconds",
                            round(sum(e["seconds"] for e in row["epochs"]), 2),
                            "excluded",
                            row.get("excluded"),
                            flush=True,
                        )
                    elif "finished" in msg:
                        receipt["worker"] = msg["finished"]
                        print("Finished", msg["finished"], flush=True)
                        numeric.update(trained=1)
                    elif (
                        "batch" not in msg
                        or msg["batch"] == msg["batches"]
                        or msg["batch"] % 250 == 0
                    ):
                        print("Step", msg, flush=True)
                    if numeric:
                        report(**numeric)
        assert "worker" in receipt
        receipt["wall"] = time.monotonic() - start
        save(where / "training.json", receipt)
    except BaseException:
        report(interrupted=1)
        raise
    retrieve(layers)


def retrieve(layers=False):
    where = PROBE if layers else OUT
    receipt = json.loads((where / "training.json").read_text())
    signature = receipt["recipe"]
    assert len(signature) == 64 and signature.isalnum()
    name = ("probe-" if layers else "work-") + signature[:12]
    result = where / name
    assert sha(result / "worker.zip") == signature and receipt["index"] == TRAIN_INDEX
    vol = private_volume()
    existing = uploaded(vol)
    copied = {}

    def get(file, want=None):
        assert Path(file).name == file
        remote = name + "/" + file
        dest = result / file
        if not dest.exists() or not want or sha(dest) != want:
            temp = dest.with_suffix(".incoming")
            with temp.open("wb") as fp:
                for buf in vol.read_file("/" + remote):
                    fp.write(buf)
            assert temp.stat().st_size == existing[remote] and (not want or sha(temp) == want)
            temp.replace(dest)
        copied[file] = sha(dest)
        if file.endswith(".json"):
            row = json.loads(dest.read_text())
            assert (row["spec"] if layers else row)["recipe"] == signature
            return row

    if layers:
        for key in ("early20", "middle", "final", "both", "sound", "cross", "combined"):
            row = get(key + ".json")
            get(key + ".npz", row["sha256"])
            print("Verified", key, flush=True)
        get("worker.json")
        assert len(copied) == 15 and all(
            path[len(name) + 1 :] in copied for path in existing if path.startswith(name + "/")
        )
        save(result / "local.json", copied)
        publish(probe_downloaded=1)
        return

    for key in (
        "fold0",
        "fold1",
        "fold2",
        "scores",
        "spectrum",
        "taps",
        "all",
        "direct",
        "timing",
        "worker",
        "out-of-fold",
    ):
        if name + "/" + key + ".json" not in existing:
            print("Not yet available", key, flush=True)
            continue
        row = get(key + ".json")
        if "weights" in row:
            for file, sig in row["weights"].items():
                assert file in {f"{key}-{e:02d}.npz" for e in (6, 9, 12)}
                get(file, sig)
        if key == "out-of-fold":
            get("out-of-fold.npy", row["sha256"])
        print("Verified", key, flush=True)
    save(result / "local.json", copied)
    if "worker.json" in copied:
        assert len(copied) == 30 and all(
            path[len(name) + 1 :] in copied for path in existing if path.startswith(name + "/")
        )
        publish(downloaded=1)


def verified_copies():
    """Require both original packs and every output in two completed run receipts."""
    expected = {}
    for folder, where, digest, prefix, count in (
        ("train", OUT, TRAIN_INDEX, "work-", 30),
        ("layers", PROBE, LAYERS_INDEX, "probe-", 15),
    ):
        source = where / "train"
        index = source / "index.json"
        if sha(index) != digest:
            raise ValueError("Different training archive")
        parts = json.loads(index.read_text())["parts"]
        expected[folder + "/index.json"] = index.stat().st_size
        receipt = json.loads((where / "training.json").read_text())
        run = prefix + receipt["recipe"][:12]
        result = where / run
        outputs = json.loads((result / "local.json").read_text())
        if (
            receipt["index"] != TRAIN_INDEX
            or len(parts) != 125
            or len(outputs) != count
            or "worker.json" not in outputs
            or sha(result / "worker.zip") != receipt["recipe"]
            or json.loads((result / "worker.json").read_text()) != receipt["worker"]
        ):
            raise ValueError("Incomplete or different run")
        for path, key, checksum in [
            *((source / p["file"], folder, p["sha256"]) for p in parts),
            *((result / name, run, h) for name, h in outputs.items()),
        ]:
            if path.is_symlink() or path.parent not in (source, result) or sha(path) != checksum:
                raise ValueError("Missing or altered local file")
            expected[key + "/" + path.name] = path.stat().st_size
    if len(expected) != 297:
        raise ValueError("Incomplete archive")
    return expected


def cleanup():
    """Remove only this run's private, fully mirrored temporary staging volume."""
    if not __debug__:
        raise RuntimeError("Safety checks require assertions enabled")
    expected = verified_copies()
    vol = private_volume()
    dirs = {path.split("/")[0] for path in expected}
    files = {}
    for entry in vol.listdir("/", recursive=True):
        key = entry.path.strip("/")
        if entry.type.name == "DIRECTORY" and key in dirs | {""}:
            continue
        if entry.type.name != "FILE" or key in files:
            raise ValueError("Unexpected entry. Leaving staging intact.")
        files[key] = entry.size
    if files != expected:
        raise ValueError(f"Unexpected contents ({len(files)} entries). Leaving staging intact.")
    print("Matched all", len(expected), "files and verified local hashes.", flush=True)
    modal.Volume.objects.delete(VOLUME, environment_name="main")
    RECEIPT.replace(OUT / "staging-removed.json")
    print("Removed experiment staging. All local data retained.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "check",
            "upload",
            "train",
            "get",
            "bundle",
            "layers",
            "probe",
            "get-probe",
            "cleanup",
        ),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "check":
        preflight(args.device)
    if args.mode == "upload":
        upload(args.device)
    if args.mode == "layers":
        upload(args.device, True)
    if args.mode == "probe":
        execute(args.device, True)
    if args.mode == "get-probe":
        retrieve(True)
    if args.mode == "train":
        execute(args.device)
    if args.mode == "get":
        retrieve()
    if args.mode == "bundle":
        print(bundle())
    if args.mode == "cleanup":
        cleanup()


if __name__ == "__main__":
    main()
