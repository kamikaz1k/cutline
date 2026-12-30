"""One revision, all runnable weights stored explicitly, no executable model code."""

from .corpus import MODEL
from scripts.nv_assets import fetch, valid

REPO = "mlx-community/nemotron-3.5-asr-streaming-0.6b"
REVISION = "e550040c0478027ed679b2b6b0d055502c103663"
DIGESTS = {
    "README.md": (2953, "974db899669025c38a337cfa782fb4ea68dbb822e4529110a9a47c61dca64e5d"),
    "config.json": (159432, "97fe51f0970514e6cac928bcaebac4dbb1dba554f980642542ffac451a0dca56"),
    "tokenizer.model": (406554, "ce3895e40806f02a26c3a225161b96ef682d6c0054bae32a245dec4258d7d291"),
    "vocab.txt": (78294, "d74b60edd1cad792cfce25dcb7e1048d78d717cf4f29acaae2854262d5189f4f"),
    "model.safetensors": (
        1276058836,
        "1b78e4551371b1438daba0e8c9e1673bb18606994c1bcc493d85c5454d428ee5",
    ),
}


def source_files():
    for name, (size, sha) in DIGESTS.items():
        if not valid(MODEL / name, sha, size):
            raise ValueError("Missing or changed streaming weights: " + name)
        yield MODEL / name


def main():
    for name, (size, sha) in DIGESTS.items():
        file = MODEL / name
        if file.exists() and not valid(file, sha, size):
            raise ValueError("Refusing to replace a modified model file: " + name)
        fetch(file, f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", sha, size)
    print("Verified", len(list(source_files())), "model files at", MODEL)


if __name__ == "__main__":
    main()
