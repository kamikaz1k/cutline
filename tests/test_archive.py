import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import check_release_privacy, restore_cutline as restore
from scripts.check_release_privacy import hub_issues, issues


def record(name, value):
    return {"path": name, "size": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def test_pinned_archives_and_space_match_the_checkout_offline():
    pins = restore.read(restore.BACKUPS / "remotes.json")
    assert set(pins) == {"model", "dataset", "space"}
    for kind in ("model", "dataset"):
        pin = pins[kind]
        manifest = restore.BACKUPS / (kind + ".json")
        data = restore.read(manifest)
        assert restore.sha(manifest) == pin["manifest_sha256"]
        assert len(data["files"]) == pin["content_files"] == pin["files"] - 2
        assert data["bytes"] == pin["content_bytes"] < pin["bytes"]
    space = restore.ROOT / "output/cutline-huggingface/space"
    files = pins["space"]["space_sha256"]
    assert len(files) == pins["space"]["files"] == 6
    assert all(restore.sha(space / name) == digest for name, digest in files.items())
    assert sum((space / name).stat().st_size for name in files) == pins["space"]["bytes"]


def test_archive_matches_cleanup_predictions_and_preserves_inputs():
    cleanup = restore.read(restore.BACKUPS / "cleanup-20261230.json")
    predictions = restore.inventory("predictions")
    model = restore.inventory("model")
    packed = restore.inventory("packed")
    local = {**packed, **restore.inventory("probe"), **restore.inventory("stock"), **restore.inventory("front")}
    rows = {x["path"]: x for x in cleanup["files"]}
    assert len(rows) == len(cleanup["files"]) == 1744
    assert set(rows).isdisjoint(model)
    assert len(predictions) == 1198
    assert len([p for p in predictions if p.endswith(".npy")]) == 584
    assert {p for p in predictions if p.endswith(".npy")} | set(local) == set(rows)
    for key, row in rows.items():
        assert key.startswith("artifacts/detection/") and key.endswith((".npy", ".npz"))
        assert (row["size"], row["sha256"]) == (local.get(key, predictions.get(key))["size"],
                                                local.get(key, predictions.get(key))["sha256"])
    assert sum(r["size"] for r in rows.values()) == cleanup["bytes"]
    assert all(Path(k).suffix in {".json", ".npy"} for k in predictions)


@pytest.mark.parametrize("bad", ("/absolute", "artifacts/../models/other", ".git/file", "data-cache/clip", "artifacts//f"))
def test_rejects_unsafe_paths(tmp_path, bad):
    with pytest.raises(ValueError):
        restore.destination(tmp_path.resolve(), bad)


def test_rejects_symlinked_parent(tmp_path):
    root = tmp_path.resolve()
    (root / "real").mkdir()
    (root / "artifacts").symlink_to(root / "real", target_is_directory=True)
    with pytest.raises(ValueError):
        restore.destination(root, "artifacts/file")


def test_install_is_verified_atomic_and_non_overwriting(tmp_path):
    root = tmp_path.resolve()
    scratch = root / "scratch"
    scratch.mkdir()
    source = scratch / "download"
    source.write_bytes(b"wrong")
    entry = record("models/head.bin", b"right")
    target = root / entry["path"]
    with pytest.raises(ValueError, match="mismatch"):
        restore.install(root, scratch, source, entry, True)
    assert not target.exists()
    source.write_bytes(b"right")
    restore.install(root, scratch, source, entry, False)
    assert not target.exists()
    restore.install(root, scratch, source, entry, True)
    source.unlink()
    source.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        restore.install(root, scratch, source, record(entry["path"], b"other"), True)
    assert target.read_bytes() == b"right"
    with pytest.raises(ValueError, match="scratch"):
        restore.install(root, scratch, target, entry, False)


def test_dry_run_restore_and_resume_are_separate(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.chdir(root)
    monkeypatch.setattr(restore, "ROOT", root)
    monkeypatch.setattr(restore, "BACKUPS", root)
    entry = record("models/checkpoint.bin", b"demo")
    target = root / entry["path"]
    (root / "model.json").write_text(json.dumps({"version": 1, "bytes": 4, "files": [entry]}))
    calls = []

    def fake_incoming(group, files, scratch):
        calls.append(group)
        f = scratch / "verified"
        f.write_bytes(b"demo")
        yield entry["path"], f

    monkeypatch.setattr(restore, "downloads", fake_incoming)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["restore", "model", *args])
        return restore.main()

    assert run() == 0 and run("--check") == 1 and not calls
    assert run("--verify-source") == 0 and not target.exists()
    assert run("--restore") == 0 and target.read_bytes() == b"demo"
    assert run("--restore") == 0 and run("--check") == 0
    assert calls == ["model", "model"]
    target.write_bytes(b"mine")
    with pytest.raises(ValueError):
        run("--restore")
    assert target.read_bytes() == b"mine" and calls == ["model", "model"]
    assert not list(root.glob(".cutline-restore-*"))


def test_split_audit_allows_only_the_reviewed_aggregate():
    path = check_release_privacy.SPLIT_SUMMARY
    data = (restore.ROOT / path).read_bytes()
    assert not issues(path, data)
    assert issues(path, data + b" ")
    assert issues(path.replace("overlap.json", "selection.json"), data)


def test_personal_settings_and_media_are_flagged_without_echoing_values():
    home = b"/Users/" + b"example/project"
    team = b"DEVELOPMENT_TEAM = " + b"X" * 10
    device = b"-".join([b"F" * n for n in [8, 4, 4, 4, 12]])
    host = b"http://" + b"100." + b"73.14.9"
    for data in (home, team, device, host, b"data:audio/wav;base64," + b"x" * 100):
        assert issues("example.md", data)
    assert issues("podcasts/Config/Local.xcconfig", b"")
    assert issues("podcasts/App/Resources/ComparisonTest.json", b"{}")
    assert issues("output/other/mix.html", b"")
    assert not issues("README.md", b"Portable setup")


def test_hub_check_is_opt_in_and_cli_propagates_the_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    seen = []

    def fake_scan(*, staged, hub):
        seen.append((staged, hub))
        return int(hub)

    monkeypatch.setattr(check_release_privacy, "scan", fake_scan)
    assert check_release_privacy.main([]) == 0
    assert check_release_privacy.main(["--hub"]) == 1
    assert check_release_privacy.main(["--staged", "--hub"]) == 1
    assert seen == [(False, False), (False, True), (True, True)]


def test_only_reviewed_static_space_is_public_even_when_model_has_same_id():
    names = ["index.html", "README.md", "METHODS.md", "aggregate.csv", "checks.csv", "metric.py"]
    pin = dict(id="kamikaz1k/cutline", revision="a" * 40, files=6, bytes=6,
               space_sha256={name: "b" * 64 for name in names})
    refs = SimpleNamespace(branches=[SimpleNamespace(name="main", target_commit=pin["revision"])],
                          tags=[], converts=[], pull_requests=[])
    files = [SimpleNamespace(rfilename=f, size=1) for f in [".gitattributes", *names]]
    info = SimpleNamespace(id=pin["id"], private=False, sdk="static", sha=pin["revision"], siblings=files)
    assert not hub_issues(pin, info, refs, kind="space")
    assert hub_issues(pin, info, refs, kind="model")
    assert hub_issues(pin, info, refs, kind="dataset")
    assert hub_issues(pin, info, refs)
    info.sdk = "docker"
    assert hub_issues(pin, info, refs, kind="space")
    info.private = True
    assert not hub_issues(pin, info, refs, kind="model")


def test_hub_preflight_rejects_public_repos_unreviewed_refs_and_file_changes():
    pin = dict(id="example/research", revision="a" * 40, files=1, bytes=12)
    head = SimpleNamespace(name="main", target_commit=pin["revision"])
    refs = SimpleNamespace(branches=[head], tags=[], converts=[], pull_requests=[])
    attrs = SimpleNamespace(rfilename=".gitattributes", size=70)
    content = SimpleNamespace(rfilename="README.md", size=12)
    info = SimpleNamespace(id=pin["id"], private=True, sha=pin["revision"], siblings=[attrs, content])
    assert not hub_issues(pin, info, refs)
    for key, value in (("private", False), ("id", "wrong/research"), ("sha", "b" * 40),
                       ("siblings", [content]), ("siblings", [attrs])):
        changed = SimpleNamespace(**{**vars(info), key: value})
        assert hub_issues(pin, changed, refs)
    for key in ("tags", "converts", "pull_requests", "branches"):
        changed = SimpleNamespace(**{**vars(refs), key: [*getattr(refs, key), head]})
        assert hub_issues(pin, info, changed)
    content.size = None
    assert hub_issues(pin, info, refs)
    content.size = 13
    assert hub_issues(pin, info, refs)
