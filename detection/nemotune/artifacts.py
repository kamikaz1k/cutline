"""Validate model, prediction and development lock receipts offline."""

from pathlib import Path

from .shared import ROOT, TRAIN, WEIGHTS, digest, read

CANDIDATES = ("frozen8", "frozen12", "tuned8", "tuned12")
LOCK = ROOT / "selection.json"


def work():
    if not (ROOT / "run.json").exists():
        # Early development inference may overlap the last training epochs.
        # Sealing and test require the full run receipt and recheck every hash.
        status = read(ROOT / "early.json")
        dest = ROOT / status["folder"]
        assert dest.parent == ROOT and dest.name.startswith("run-")
        assert digest(dest / "early.json") == status["receipt"]
        early = read(dest / "early.json")
        assert early["spec"] == read(dest / "run.json")["spec"]
        assert early["spec"]["recipe"] == digest(dest / "worker.zip")
        assert early["spec"]["index"] == digest(TRAIN / "index.json")
        return dest, early["weights"]
    status = read(ROOT / "run.json")
    dest = ROOT / status["folder"]
    assert dest.parent == ROOT and dest.name.startswith("run-")
    assert digest(dest / "run.json") == status["receipt"]
    assert digest(dest / "local.json") == status["hashes"]
    local = read(dest / "local.json")
    assert digest(dest / "worker.json") == local["worker.json"]
    row = read(dest / "run.json")
    assert row["worker"] == read(dest / "worker.json")
    assert row["spec"]["recipe"] == digest(dest / "worker.zip")
    assert row["spec"]["index"] == digest(TRAIN / "index.json")
    assert row["worker"]["encoder"] == 604545024
    assert row["worker"]["weights"] == {k: v for k, v in local.items() if k != "worker.json"}
    return dest, local


def weights(name, check=True):
    assert name in CANDIDATES
    dest, local = work()
    names = [name + "-head.npz"]
    if name.startswith("tuned"):
        names.extend(f"{name}-layer{i:02d}.npz" for i in range(1, 25))
    if check:
        assert all(digest(dest / k) == local[k] for k in names)
    return {k: local[k] for k in names}


def raw(split):
    idx = read(ROOT / split / "index.json")
    assert (
        idx["split"] == split
        and idx["manifest"] == read(ROOT.parent / "sample.json")[split]["sha256"]
    )
    assert idx["model"] == read(TRAIN / "index.json")["model"] and idx["events"] == 0
    return idx


def locked():
    assert digest(LOCK) == (ROOT / "selection.sha256").read_text().strip()
    d = read(LOCK)
    assert d["worker"] == digest(ROOT / "run.json")
    for key, value in d["code"].items():
        assert digest(Path(key)) == value
    return d


def eligible(split):
    if split == "dev":
        return CANDIDATES
    if split != "test":
        raise ValueError("Unknown evaluation partition")
    return tuple(sorted({s["name"] for s in locked()["settings"]}))


def check_base():
    assert digest(WEIGHTS) == read(TRAIN / "index.json")["model"]
