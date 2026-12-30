"""Check, package or restore only the original 51-second sample and credits."""
import argparse
import hashlib
from pathlib import Path
import zipfile

RESOURCES = Path(__file__).resolve().parents[1] / "App/Resources"
# The listening mix is frozen independently of detector scores and word timings.
FILES = {
    "PodcastMix.wav": (1631084, "ca05b86b96937a682952e7e9c6160fe5d61d57e580590dea6c4f37c1ea50575f"),
    "PodcastSources.txt": (744, "51c20e56b72f2567b93a7b60358494ad285f03d804edb425e1b5b3fcb1c2b559"),
}


def verify(name, data):
    size, digest = FILES[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected contents in {name}")
    return data


def check(folder):
    return {name: verify(name, (folder / name).read_bytes()) for name in FILES}


def read_package(path):
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(FILES):
            raise ValueError("Expected just PodcastMix.wav and PodcastSources.txt")
        for name, (size, _) in FILES.items():
            if archive.getinfo(name).file_size != size:
                raise ValueError(f"Unexpected length for {name}")
        return {name: verify(name, archive.read(name)) for name in FILES}


def restore(path, folder):
    parts = read_package(path)
    missing = []
    for name in FILES:
        dest = folder / name
        if dest.is_symlink():
            raise ValueError(f"Refusing symbolic link for {name}")
        if dest.exists():
            verify(name, dest.read_bytes())
        else:
            missing.append(name)
    folder.mkdir(parents=True, exist_ok=True)
    for name in missing:
        with (folder / name).open("xb") as out:
            out.write(parts[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESOURCES)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--pack", type=Path, help="Write a new local sample ZIP")
    options.add_argument("--restore", type=Path, help="Restore missing files from a sample ZIP")
    args = parser.parse_args()
    if args.restore:
        restore(args.restore, args.folder)
    parts = check(args.folder)
    if args.pack:
        if not args.pack.exists():
            with zipfile.ZipFile(args.pack, "x") as archive:
                for name, data in parts.items():
                    archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        read_package(args.pack)
    print("Checked the original 50.97-second sample and recording credits.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Podcast sample check failed. {error}") from None
