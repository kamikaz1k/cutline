"""Fetch only the offline labeling models and the CC BY NaturalVoices speaker IDs."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from .nv_transfer import BASE, SOURCE

PUBLIC = BASE.parent / "public/naturalvoices"
ASSETS = Path("models/training")
GROUPS = PUBLIC / "episode-groups.json"
MODELS = {"aligner": "Qwen3-ForcedAligner-0.6B-8bit", "asr": "parakeet-tdt-0.6b-v2"}


def valid(file, sha, size):
    if not file.is_file() or (size is not None and file.stat().st_size != size):
        return False
    with file.open("rb") as stream:
        return not sha or hashlib.file_digest(stream, "sha256").hexdigest() == sha


def fetch(dest, url, sha256, size=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if valid(dest, sha256, size):
        return
    temp = dest.with_suffix(dest.suffix + ".download")
    print("Fetching", dest.name, flush=True)
    subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "4",
            "--max-time",
            "1200",
            "--output",
            str(temp),
            url,
        ],
        check=True,
    )
    if not valid(temp, sha256, size):
        raise ValueError(f"Incorrect download for {dest.name}")
    temp.replace(dest)


def metadata():
    fetch(
        PUBLIC / "annotations.tar.gz",
        f"{SOURCE}/NV_VC_870h_Annotation.tar.gz",
        "7329ec313daa1792b4d14c9ae71f50440d332a650ccded864af338c0697b2999",
    )
    fetch(
        PUBLIC / "audio_license.csv",
        "https://raw.githubusercontent.com/Lab-MSP/NaturalVoices/main/audio_license.csv",
        "04959da77b3cb4cf62985fe44f41da391509b84d821a4d7eeac5280a24bf0dd5",
    )


def components(d):
    # Pool episodes associated with the same corpus speaker identifier.
    # Do not retain demographic fields or reconstruct any person's identity.
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for speaker in d.values():
        eps = sorted(k for k in speaker if re.fullmatch(r"MSP-PODCAST_\d{4}", k))
        for key in eps:
            a, b = root(eps[0]), root(key)
            parent[max(a, b)] = min(a, b)
    return {k: root(k) for k in sorted(parent)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("metadata", "groups", *MODELS),
        default=["metadata", "groups", "aligner", "asr"],
    )
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_suffix(".json").read_text())
    for part in args.parts:
        if part == "metadata":
            metadata()
            continue
        obj = manifest[part]

        def get(folder):
            for name, validation in obj["files"].items():
                url = f"https://huggingface.co/{obj['source']}/resolve/{obj['revision']}/{name}"
                fetch(folder / name, url, **validation)

        if part == "groups":
            if not GROUPS.exists():
                with tempfile.TemporaryDirectory() as tmp:
                    get(Path(tmp))
                    groups = components(
                        json.loads(
                            (Path(tmp) / "naturalvoices_speakers.json").read_text()
                        )
                    )
                if len(groups) != 3500:
                    raise ValueError(f"Unexpected episode count {len(groups)}")
                PUBLIC.mkdir(exist_ok=True, parents=True)
                GROUPS.write_text(json.dumps(groups, indent=2) + "\n")
                print(
                    "Used",
                    len(groups),
                    "episode IDs in",
                    len(set(groups.values())),
                    "groups",
                    flush=True,
                )
        else:
            get(ASSETS / MODELS[part])
            print("Saved", part, flush=True)


if __name__ == "__main__":
    main()
