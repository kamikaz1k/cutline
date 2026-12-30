"""Exercise the public iPhone installer offline with tiny placeholder bytes."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

import pytest

from podcasts.Scripts import public_models as models


def digest(value):
    return {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def test_pins_match_the_reviewed_archive_and_git_map():
    assert (models.RELEASE / "NVIDIA-License.txt").read_bytes() == models.DOCUMENTS["NVIDIA-License.txt"].read_bytes()
    assert (models.RESOURCES / "Notice.txt").read_text().startswith(models.DOCUMENTS["Notice.txt"].read_text())
    files = models.manifest()
    assert set(files) == {"NemoStream.bin", "NemoStream.json", "NemoRapid.bin", "NemoRapid.json"}
    assert re.fullmatch("[0-9a-f]{40}", (models.RELEASE / "revision.txt").read_text().strip())
    archive = json.loads((models.ROOT / "backups/model.json").read_text())["files"]
    pairs = {Path(f["path"]).name: f for f in archive
             if f["path"].startswith("artifacts/podcasts/paired/")}
    for name, item in files.items():
        assert item == {k: pairs[name][k] for k in ("size", "sha256")}
    models.verify(models.TARGET / "NemoRapid.json", files["NemoRapid.json"])


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    values = {"NemoStream.bin": b"stream", "NemoRapid.bin": b"rapid"}
    for name, value in list(values.items()):
        values[name.replace(".bin", ".json")] = json.dumps(digest(value)).encode()
    files = {name: digest(v) for name, v in values.items()}
    release = tmp_path / "release"
    release.mkdir()
    target = tmp_path / "artifacts/podcasts/paired"
    monkeypatch.setattr(models, "ROOT", tmp_path)
    monkeypatch.setattr(models, "RELEASE", release)
    monkeypatch.setattr(models, "TARGET", target)
    monkeypatch.setattr(models, "RESOURCES", tmp_path / "Resources")
    (release / "revision.txt").write_text("c" * 40)
    (release / "manifest.json").write_text(json.dumps({"format": 1, "files": files}))
    (tmp_path / "backups").mkdir()
    records = [{"path": f"artifacts/podcasts/paired/{name}", **item} for name, item in files.items()]
    (tmp_path / "backups/model.json").write_text(json.dumps({"files": records}))
    calls = []

    def curl(command, check):
        assert check and command[:2] == ["curl", "-q"]
        assert command[-1].startswith("https://huggingface.co/kamikaz1k/cutline-pods/resolve/" + "c" * 40 + "/")
        filename = command[-1].split("/")[-1]
        calls.append(filename)
        Path(command[command.index("--output") + 1]).write_bytes(values[filename])

    monkeypatch.setattr(subprocess, "run", curl)
    return target, values, calls


def test_anonymous_restore_is_idempotent_and_stages_only_eight_files(fixture, tmp_path):
    target, values, calls = fixture
    with pytest.raises(ValueError, match="Missing"):
        models.prepare(False)
    assert not calls
    target.mkdir(parents=True)
    (target / "NemoRapid.json").write_bytes(values["NemoRapid.json"])
    models.prepare(True)
    models.prepare(True)
    models.prepare(False)
    assert calls == ["NemoStream.bin", "NemoStream.json", "NemoRapid.bin"]
    (target / "local-only.txt").write_text("excluded")
    output = tmp_path / "stage"
    models.stage(output)
    assert {p.name for p in output.iterdir()} == set(values) | {
        "README.md", "manifest.json", "NVIDIA-License.txt", "Notice.txt"}
    with pytest.raises(FileExistsError):
        models.stage(output)


def test_checks_before_downloading_and_preserves_conflicts(fixture):
    target, _, calls = fixture
    target.mkdir(parents=True)
    conflict = target / "NemoRapid.bin"
    conflict.write_bytes(b"other")
    with pytest.raises(ValueError, match="differs"):
        models.prepare(True)
    assert not calls and conflict.read_bytes() == b"other"


def test_rejects_bad_download_before_install(fixture):
    target, values, _ = fixture
    values["NemoStream.bin"] = b"broken"
    with pytest.raises(ValueError, match="differs"):
        models.prepare(True)
    assert list(target.iterdir()) == []


def test_interrupted_download_can_resume(fixture, monkeypatch):
    target, values, calls = fixture
    curl = subprocess.run

    def interrupted(command, check):
        curl(command, check)
        if calls[-1] == "NemoRapid.bin":
            raise subprocess.CalledProcessError(18, command)

    monkeypatch.setattr(subprocess, "run", interrupted)
    with pytest.raises(subprocess.CalledProcessError):
        models.prepare(True)
    assert {p.name for p in target.iterdir()} == {"NemoStream.bin", "NemoStream.json"}
    monkeypatch.setattr(subprocess, "run", curl)
    models.prepare(True)
    assert {p.name for p in target.iterdir()} == set(values)
    assert calls.count("NemoStream.bin") == 1


def test_rejects_symlinks_and_unexpected_paths(fixture, tmp_path):
    target, _, calls = fixture
    target.mkdir(parents=True)
    (target / "NemoRapid.bin").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="regular file"):
        models.prepare(True)
    assert not calls
    path = models.RELEASE / "manifest.json"
    data = json.loads(path.read_text())
    data["files"]["../unexpected"] = data["files"].pop("NemoRapid.bin")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unexpected public model manifest"):
        models.prepare(True)
    assert not calls
