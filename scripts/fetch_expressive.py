"""Download only data and safetensors for the optional stock-voice generator."""

import hashlib
import json
import subprocess
from pathlib import Path

REV = "f35faf19b0cc2160865af64ecf0f22f83d335135"
REPO = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit"
ROOT = Path("models/training/qwen-custom")


def main():
    curl = ["curl", "-fsSL", "--retry", "3", "--max-time", "1200"]
    meta = json.loads(
        subprocess.check_output(
            curl + [f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true"]
        )
    )
    if meta["sha"] != REV:
        raise ValueError("Unexpected revision")
    for item in meta["siblings"]:
        name = item["rfilename"]
        if not name.endswith((".json", ".safetensors", ".txt", ".md")):
            continue
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Invalid model path")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size != item["size"]:
            tmp = path.with_suffix(".partial")
            subprocess.run(
                curl + ["-o", str(tmp), f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"],
                check=True,
            )
            if tmp.stat().st_size != item["size"]:
                raise ValueError(f"Truncated download: {name}")
            tmp.replace(path)
        if "lfs" in item:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != item["lfs"]["sha256"]:
                    raise ValueError(f"Wrong hash: {name}")
        print("verified", name, flush=True)


if __name__ == "__main__":
    main()
