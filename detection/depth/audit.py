"""Cross-check all retained checkpoints with their receipts and the actual worker archive."""

import json
import zipfile
from pathlib import Path

from . import DEPTHS, SEED
from .common import ROOT, read, sha
from .package import TAGS, depth, source


def training():
    file = read(ROOT / "run.json")
    folder = ROOT / file["folder"]
    assert folder.parent == ROOT and sha(folder / "run.json") == file["receipt"]
    archive = read(folder / "run.json")
    worker = archive["worker"]
    spec = worker["spec"]
    assert spec == archive["spec"] and spec["protocol"] == sha(
        Path("docs/DEPTH_PROTOCOL.md")
    )
    assert spec["recipe"] == sha(folder / "worker.zip")
    with zipfile.ZipFile(folder / "worker.zip") as z:
        assert all(z.read(k) == Path(k).read_bytes() for k in z.namelist())
    assert sha(folder / "local.json") == file["hashes"]
    files = read(folder / "local.json")
    assert len(files) == 94 and worker == read(folder / "worker.json")
    assert all(sha(folder / k) == v for k, v in files.items())
    assert len(worker["weights"]) == 92 and all(
        files[k] == v for k, v in worker["weights"].items()
    )
    assert read(folder / "checkpoints.json")["weights"] == worker["weights"]
    assert (
        worker["seed"] == SEED
        and len(worker["epochs"]) == 48
        and worker["batches"] == 551
    )
    all_files = {}
    for t in TAGS:
        f, names = source(t)
        assert f == folder and len(names) == depth(t) + 1
        assert read(ROOT / (t + ".json"))["changes"] == worker["changes"][t]
        assert not set(all_files) & set(names)
        all_files.update(names)
    assert all_files == worker["weights"]
    progress = [
        json.loads(line)
        for line in (folder / "progress.jsonl").read_text().splitlines()
    ]
    assert [q["checkpoint"] for q in progress if "checkpoint" in q] == list(TAGS)
    for d in DEPTHS:
        rows = [r for r in worker["epochs"] if r["depth"] == d]
        assert [r["epoch"] for r in rows] == list(range(1, 13))
        assert all(e["grad"] > 0 and e["phase"] == 2 for e in rows[5:])
        assert all(e["phase"] == 1 for e in rows[:5])
        assert all(abs(q["loss"] - q["hard"] - 0.5 * q["kd"]) < 1e-5 for q in rows)
        assert worker["parameters"][str(d)]["encoder"] == d * 25189376
    print(
        worker["gpu"],
        worker["seconds"],
        "seconds",
        worker["peak"],
        "GB",
        worker["batches"] * 48,
        "updates",
    )
    print(len(files), "files", sum((folder / k).stat().st_size for k in files), "bytes")
    return worker


if __name__ == "__main__":
    training()
