"""Keep the training archive and development decisions checkable offline."""

import zipfile
from pathlib import Path

from .paths import MODEL_SHA, PREV_TRAIN_SHA, ROOT, TRAIN_SHA, digest, read

NAMES = ("step8", "step12")
LOCK = ROOT / "selection.json"


def work(name=None):
    root = ROOT / "run.json"
    early = not root.is_file()
    if early:
        assert name == "step8"
        root = ROOT / "early.json"
    meta = read(root)
    p = ROOT / meta["folder"]
    assert p.parent == ROOT and p.name.startswith("run-")
    file = p / ("early.json" if early else "run.json")
    assert digest(file) == meta["receipt"]
    doc = read(file)
    info = doc if early else doc["worker"]
    spec = info["spec"]
    assert spec == read(p / "run.json")["spec"] and spec["folder"] == p.name
    assert spec["manifest"] == TRAIN_SHA and spec["base"] == MODEL_SHA
    assert digest(ROOT / "train/index.json") == spec["index"]
    assert read(ROOT / "train/index.json")["input"]["prev"] == PREV_TRAIN_SHA
    assert digest(p / "worker.zip") == spec["recipe"]
    with zipfile.ZipFile(p / "worker.zip") as bundle:
        assert all(Path(k).read_bytes() == bundle.read(k) for k in bundle.namelist())
    assert info["encoder"] == 604545024 and info["seed"] == 20619
    if not early:
        assert len(info["epochs"]) == 12 and digest(p / "local.json") == meta["hashes"]
        hashes = read(p / "local.json")
        assert hashes.pop("worker.json") == digest(p / "worker.json") and hashes == info["weights"]
        assert read(p / "worker.json") == info
    return p, info


def weights(name, check=True):
    assert name in NAMES
    path, info = work(name)
    keys = [name + "-head.npz"] + [f"{name}-layer{j:02d}.npz" for j in range(1, 25)]
    assert len(info["changes"][name]) == 24 and min(info["changes"][name]) > 0.0
    if check:
        assert all(digest(path / k) == info["weights"][k] for k in keys)
    return path, {k: info["weights"][k] for k in keys}


def locked():
    assert digest(LOCK) == (ROOT / "selection.sha256").read_text().strip()
    v = read(LOCK)
    assert digest(ROOT / "run.json") == v["run"]
    for path, h in v["code"].items():
        assert digest(Path(path)) == h, path
    return v


def available(split):
    if split == "dev":
        return NAMES
    if split != "test":
        raise ValueError("Expected dev or test")
    selected = {r["name"] for r in locked()["settings"]}
    assert selected and selected.issubset(NAMES)
    return tuple(name for name in NAMES if name in selected)
