"""Fetch or stage the two reviewed Cutline Pods exports, independent of the research archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "podcasts/Release"
TARGET = ROOT / "artifacts/podcasts/paired"
RESOURCES = ROOT / "podcasts/App/Resources"
REPO = "kamikaz1k/cutline-pods"
NAMES = ("NemoStream.bin", "NemoStream.json", "NemoRapid.bin", "NemoRapid.json")
DOCUMENTS = {
    "README.md": RELEASE / "README.md",
    "Notice.txt": RELEASE / "Notice.txt",
    "NVIDIA-License.txt": RESOURCES / "NVIDIA-License.txt",
    "manifest.json": RELEASE / "manifest.json",
}


def manifest():
    data = json.loads((RELEASE / "manifest.json").read_text())
    files = data["files"]
    if data["format"] != 1 or set(files) != set(NAMES):
        raise ValueError("Unexpected public model manifest")
    for item in files.values():
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]) or not 0 < item["size"] < 2**31:
            raise ValueError("Invalid model digest or file size")
    return files


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(path, item):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name} must be a regular file")
    if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
        raise ValueError(f"{path.name} differs from the pinned release. Move it aside before restoring.")


def fetch(path, item, revision):
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/{path.name}"
    print(f"Downloading {path.name} ({item['size'] / 1e6:.2f} MB)", flush=True)
    with tempfile.TemporaryDirectory(prefix=".models-", dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        subprocess.run(["curl", "-q", "--fail", "--location", "--show-error",
                        "--progress-bar" if sys.stderr.isatty() else "--silent",
                        "--proto", "=https", "--proto-redir", "=https",
                        "--retry", "3", "--connect-timeout", "30", "--output", str(staged), url],
                       check=True)
        verify(staged, item)
        # Publish atomically, refusing to overwrite a file another process just created.
        os.link(staged, path)


def check_optional():
    optional = ("Redactor.mlpackage", "Phonetic.mlpackage", "MFCC.bin")
    if not any(os.path.lexists(RESOURCES / name) for name in optional):
        return
    files = json.loads((ROOT / "backups/model.json").read_text())["files"]
    assets = [f for f in files if f["path"].startswith("podcasts/App/Resources/")
              and Path(f["path"]).parts[3] in optional]
    if {Path(f["path"]).parts[3] for f in assets} != set(optional):
        raise ValueError("Incomplete local compact detector inventory")
    for asset in assets:
        path = ROOT / asset["path"]
        if not path.resolve().is_relative_to(RESOURCES.resolve()):
            raise ValueError("Unexpected external compact detector path")
        verify(path, asset)
    print("Verified the optional local MatchboxNet detector.")


def prepare(restore):
    files = manifest()
    if restore:
        revision = (RELEASE / "revision.txt").read_text().strip()
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Expected an immutable Hugging Face commit")
        TARGET.mkdir(exist_ok=True, parents=True)
    missing = []
    for name in NAMES:
        path = TARGET / name
        if not os.path.lexists(path):
            missing.append(name)
        else:
            verify(path, files[name])
            print(f"Verified {name}", flush=True)
    if missing and not restore:
        raise ValueError(f"Missing {', '.join(missing)}. Run podcasts/Scripts/prepare-models.sh --restore")
    for name in missing:
        fetch(TARGET / name, files[name], revision)
        print(f"Verified {name}", flush=True)
    check_optional()
    print("Both Nemotron detectors are ready.")


def stage(folder):
    # An empty directory and explicit file list keep private data out of release history.
    files = manifest()
    archive = {f["path"]: f for f in json.loads((ROOT / "backups/model.json").read_text())["files"]}
    for name in NAMES:
        path = TARGET / name
        archived = archive[path.relative_to(ROOT).as_posix()]
        if any(files[name][key] != archived[key] for key in ("size", "sha256")):
            raise ValueError(f"{name} does not match the research inventory")
        verify(path, files[name])
        if name.endswith(".json"):
            desc = json.loads(path.read_text())
            binary = files[path.with_suffix(".bin").name]
            if any(desc[k] != binary[k] for k in ("size", "sha256")):
                raise ValueError(f"Wrong binary for {name}")
    folder.mkdir(mode=0o700)
    for name, source in {**DOCUMENTS, **{n: TARGET / n for n in NAMES}}.items():
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Unexpected source for {name}")
        shutil.copyfile(source, folder / name)
        if name in files:
            verify(folder / name, files[name])
        print(name)
    print("Staged locally. Review these eight files before publishing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="verify existing files offline (default)")
    group.add_argument("--restore", action="store_true", help="download missing release files")
    group.add_argument("--stage", type=Path, metavar="NEW_DIRECTORY", help="prepare a release locally")
    args = parser.parse_args()
    try:
        if args.stage:
            stage(args.stage)
        else:
            prepare(args.restore)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Model setup failed. {exc}\n")


if __name__ == "__main__":
    main()
