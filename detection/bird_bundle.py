"""Create the locked, audio-free MLX inference application for local Apple silicon use."""

from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .bird_data import PILOT, WEIGHTS, read
from .bird_io import digest

LAUNCHER = '''"""Emit JSON alerts for mono PCM16 at 16 kHz. See README.md for details."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from detection.bird_live import main

base=Path(sys.argv[0]).resolve()
if base.is_file() and base.suffix in (".zip",".pyz"):
    with TemporaryDirectory(prefix="earlybird-") as tmp:
        with ZipFile(base) as z:
            for name in {files}:
                (Path(tmp)/name).write_bytes(z.read("weights/"+name))
        main(Path(tmp)/"detector.json")
else:
    main(Path(__file__).resolve().parent/"weights"/"detector.json")
'''

README = """# Cutline · Earlybird speech detector

An offline research detector for Apple silicon Macs. The classifier recognizes five classes spanning six English word forms. It can miss targets and falsely flag ordinary speech. It produces JSON alerts and optionally writes an edited WAV. It leaves the input untouched.

Use Python 3.12, MLX 0.32.0 and NumPy 2.5.1. In the experiment workspace the existing MLX environment already includes both packages.

```sh
python3 cutline-earlybird.zip --help
python3 cutline-earlybird.zip my-16k-mono.wav
python3 cutline-earlybird.zip --profile delay100_f20 my-16k-mono.wav
python3 cutline-earlybird.zip --profile delay250_f20 --extend --output muted.wav my-16k-mono.wav
python3 cutline-earlybird.zip --step-ms 40 --profile delay100_f20 --extend --output fast.wav my-16k-mono.wav
```

Pass a mono, 16-bit, 16 kHz PCM WAV path, or use a hyphen for headerless signed little-endian 16 kHz mono PCM on standard input. From an unpacked archive use `python3 path/to/unpacked/folder/` in place of `python3 cutline-earlybird.zip`. Reading proceeds forward only. Each alert reports the class, audio heard through that input time in milliseconds, and that step's processing time. The class “fuck” covers both the base and inflected form. Timestamps are on the source clock. An alert is not a word boundary.

Default uses the same rule for all playback delays. Optional profiles include `delay100_f20`, `delay250_f20`, `delay500_f20`, plus the corresponding `f48` settings and `guarded` on the standard 80 ms clock. The suffix names a false-alarm calibration budget over 8.14 hours of ordinary development speech. It does not guarantee a false-alarm rate. The more permissive settings can cause substantially more interruptions. Shorter 40 or 20 ms updates run the encoder more frequently with the same weights.

Choose a new output filename. The editor preserves the duration and all unmuted samples. It simulates the requested playback delay on the source clock, accounting for measured processing time, queue, a 20 ms guard and edits beginning on 20 ms blocks. The fixed mute ends 240 ms after the trigger input. The `--extend` option uses subsequent evidence while that cut is still editable. With a named profile the delay defaults to its budget. Without a profile it defaults to 250 ms, adjustable with `--delay-ms`. This is a file and PCM processor. It does not intercept other apps’ audio.

Includes a fine-tuned speech encoder derived from Sahil Mahendrakar's Earlybird-29M, itself derived from Moonshine. See the accompanying upstream LICENSE and NOTICE. Training used selected NaturalVoices podcast speech. No recordings, held-out timings, transcripts or teacher are needed to run this archive.
"""


def bundle():
    cfg = read(WEIGHTS / "detector.json")
    files = ["detector.json", cfg["head"], cfg["encoder_file"]]
    assert all(Path(k).name == k for k in files)
    assert digest(WEIGHTS / files[1]) == cfg["sha256"]
    assert digest(WEIGHTS / files[2]) == cfg["encoder_sha256"]
    for hop in (40, 20):
        path = WEIGHTS / f"clock-{hop}.json"
        assert read(path)["primary"] == digest(WEIGHTS / "detector.json")
        files.append(path.name)
    contents = {
        "__main__.py": LAUNCHER.format(files=files).encode(),
        "README.md": README.encode(),
        "requirements.txt": b"mlx==0.32.0\nnumpy==2.5.1\n",
    }
    for k in files:
        contents["weights/" + k] = (WEIGHTS / k).read_bytes()
    for k in ["LICENSE", "NOTICE"]:
        contents[k] = (WEIGHTS.parent / "earlybird" / k).read_bytes()
    for name in [
        "__init__",
        "bird_live",
        "bird_encoder",
        "bird_policy",
        "bird_io",
        "bird_package",
        "bird_edit",
    ]:
        key = f"detection/{name}.py"
        contents[key] = Path(key).read_bytes()
    for name in ["__init__", "vocabulary"]:
        key = f"matchbox/{name}.py"
        contents[key] = Path(key).read_bytes()
    dst = PILOT / "cutline-earlybird.zip"
    with ZipFile(dst, "w", compression=ZIP_STORED) as z:
        for key, value in contents.items():
            z.writestr(ZipInfo(key), value)
    with ZipFile(dst) as z:
        assert z.testzip() is None
        assert all(z.read(k) == v for k, v in contents.items())
    print(dst, dst.stat().st_size, digest(dst))


if __name__ == "__main__":
    bundle()
