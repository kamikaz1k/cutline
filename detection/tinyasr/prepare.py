"""Fetch only the requested public English bundles, check pins and build offline."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("artifacts/tinyasr")
SRC = ROOT / "upstream/runtime"
MODELS = ROOT / "models"
LIB = SRC / "target/release" / ("libtinyasr.dylib" if sys.platform == "darwin" else "libtinyasr.so")
CODE = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
MODEL = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
RUST_HASH = "3cf2ac84390de236ee55480c5d8c21cc2287d3704b0ac61303f03ad03112cc0c"
PINS = {
    "en-ru-uk.tzf": "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    "en-es-it-pt.tzf": "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
    "en-fa.tzf": "026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411",
    "en-km.tzf": "3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590",
    "silero_vad.onnx": "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
}
PACKS = tuple(x[:-4] for x in PINS if x.endswith(".tzf"))


def fetch(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "-qfsSL", "--retry", "3", "--proto", "=https", url, "-o", tmp], check=True)
        tmp.replace(path)
    return path.read_bytes()


def prepare(name):
    gz = name + ".gz"
    local = ROOT / "upstream/tinyasr/models" / gz
    raw = (
        local.read_bytes()
        if local.exists()
        else fetch(
            ROOT / "upstream/downloads" / gz,
            f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{MODEL}/models/{gz}",
        )
    )
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f"Unexpected model digest for {name}")
    data = gzip.decompress(raw)
    dest = MODELS / name
    if not dest.exists() or dest.read_bytes() != data:
        dest.write_bytes(data)
    print(f"{name} verified, {len(data):,} bytes unpacked")


def runtime():
    obj = json.loads(
        fetch(
            ROOT / "upstream/tree.json",
            f"https://api.github.com/repos/dkaraush/tinyasr/git/trees/{CODE}?recursive=1",
        )
    )
    if obj["sha"] != CODE or obj["truncated"]:
        raise ValueError("Incomplete or changed upstream source tree")

    def source(f):
        path = Path(f["path"])
        if path.is_absolute() or ".." in path.parts or f["type"] != "blob":
            return
        if path.parts[0] not in ("include", "src", "Cargo.toml", "README.md", "LICENSE"):
            return
        data = fetch(SRC / path, f"https://raw.githubusercontent.com/dkaraush/tinyasr/{CODE}/{path}")
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != f["sha"]:
            raise ValueError(f"Source mismatch in {path}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(source, obj["tree"]))
    verify_source()
    build(SRC)


def verify_source():
    files = sorted([SRC / "Cargo.toml", *(SRC / "src").rglob("*.rs")])
    source_bytes = b"".join(
        str(p.relative_to(SRC)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest() for p in files
    )
    if hashlib.sha256(source_bytes).hexdigest() != RUST_HASH:
        raise ValueError("Rust sources differ from the reviewed version")


def build(directory):
    env = dict(os.environ, RUSTFLAGS="-C target-cpu=native")
    cargo = ["cargo"]
    if shutil.which("rustup"):
        stable = Path(
            subprocess.check_output(
                ["rustup", "which", "--toolchain", "stable", "rustc"], text=True
            ).strip()
        ).parent
        env["PATH"] = str(stable) + os.pathsep + env["PATH"]
        cargo = ["rustup", "run", "stable", "cargo"]
    subprocess.run(
        [
            *cargo,
            "rustc",
            "--offline",
            "--release",
            "--lib",
            "--features",
            "c-api",
            "--crate-type",
            "cdylib",
            "-j1",
        ],
        cwd=directory,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", nargs="+", choices=PACKS, default=list(PACKS))
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True, parents=True)
    runtime()
    for file in ["silero_vad.onnx", *(p + ".tzf" for p in args.packs)]:
        prepare(file)
