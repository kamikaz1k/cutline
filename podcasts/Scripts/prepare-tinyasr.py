"""Build the pinned TinyASR C API offline for a device or local player check."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    "iphoneos": "aarch64-apple-ios",
    "iphonesimulator": "aarch64-apple-ios-sim",
    "macosx": "aarch64-apple-darwin",
}
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from detection.tinyasr.prepare import MODELS, SRC, verify_source

RESOURCES = ROOT / "podcasts/App/Resources"
MODELS_AND_HASHES = {
    "TinyASR.tzf": ("en-ru-uk.tzf", "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"),
    "TinyVAD.onnx": ("silero_vad.onnx", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
}
MODULE = 'module TinyASRNative {\n    header "tinyasr.h"\n    link "tinyasr"\n    export *\n}\n'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def copy(src, dest, pin=None):
    expected = digest(src)
    if not expected or (pin and expected != pin):
        raise SystemExit(f"Missing or changed TinyASR input {src}")
    if digest(dest) != expected:
        tmp = dest.with_suffix(dest.suffix + ".part")
        shutil.copyfile(src, tmp)
        tmp.replace(dest)


def prepare(platform):
    if not (SRC / "Cargo.toml").is_file():
        raise SystemExit("Run python3 -m detection.tinyasr.prepare --packs en-ru-uk first.")
    verify_source()
    if (SRC / "build.rs").exists():
        raise SystemExit("Unexpected build script in TinyASR runtime")
    triple = TARGETS[platform]
    folder = Path("artifacts/podcasts/tinyasr") / platform
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, IPHONEOS_DEPLOYMENT_TARGET="18.0")
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    if shutil.which("rustup"):
        rust = subprocess.check_output(["rustup", "which", "--toolchain", "stable", "rustc"], text=True)
        env["PATH"] = str(Path(rust.strip()).parent) + os.pathsep + env["PATH"]
    subprocess.run(["cargo", "build", "--offline", "--locked", "--release", "-j1",
                    "--lib", "--features", "c-api", "--target", triple], cwd=SRC, env=env, check=True)
    copy(SRC / "target" / triple / "release/libtinyasr.a", folder / "libtinyasr.a")
    copy(SRC / "include/tinyasr.h", folder / "tinyasr.h",
         "56637eb7785bbe79e38f97dc445ff47773f4f24ae1aa18bf379d1aec177962d5")
    for target, (source, pin) in MODELS_AND_HASHES.items():
        copy(MODELS / source, (RESOURCES if platform == "iphoneos" else folder) / target, pin)
    if platform == "iphoneos":
        copy(SRC / "LICENSE", RESOURCES / "TinyASR-License.txt",
             "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")
    module = folder / "module.modulemap"
    if not module.exists() or module.read_text() != MODULE:
        module.write_text(MODULE)
    print(f"Verified TinyASR en-ru-uk and Silero VAD for {platform}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=TARGETS, default="iphoneos")
    prepare(parser.parse_args().platform)
