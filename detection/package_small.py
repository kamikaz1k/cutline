"""Build a private, training-data-free detector package for the two CPU models."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .direct import digest
from .tiny import load_tiny

OUTPUT = Path("artifacts/detection/Cutline-small.zip")
DOC = """# Cutline small detectors

Local English speech research only. Do not redistribute this package. The models use six exact English forms grouped into five acoustic classes. A false alert can affect ordinary speech. An alert is a signal for a downstream player and cannot guarantee that a word was fully covered.

Use Python 3.11 and the included requirements. Start in the unzipped folder.

```sh
python3.11 -m venv .trainenv
.trainenv/bin/python -m pip install -r requirements.txt
./scripts/detect.sh student /path/to/recording.wav
./scripts/detect.sh studentstrict /path/to/recording.wav
./scripts/detect.sh labels /path/to/recording.wav
```

The student uses distillation. The labels model uses the same architecture and supervised labels alone. Add the suffix `strict` to either model name for the lower-false-alarm threshold. Models were selected on recorded podcast clips. Different sources, accents, noises and levels can change both misses and false alerts.

With FFmpeg installed the launcher can decode local compressed files. Without FFmpeg, WAV input must be 16-bit mono PCM at 16 kHz. To consume raw signed little-endian mono 16 kHz PCM use `./scripts/detect.sh student -`. Add `--no-flush` to discard trailing partial blocks and skip silence padding. The first input block is 20 ms and later steps use 80 ms. Default finite streams feed about 0.58 to 0.90 s of trailing silence rounded to a complete block. Alerts at the tail can have a time beyond the input duration.

Each line of standard output is a JSON object. The label identifies the acoustic class. input_ms is the time of the most recent input sample rounded up to the input block. It is not the word start. step_ms is the measured processing time for that update. No transcript, mic capture, speech example, inference API or teacher weights are required.

Only the student and labels modes are included in this package. The larger model and the training and evaluation code remain with the research project.
"""


def sources():
    yield Path("scripts/detect.sh")
    for name in ("__init__", "acoustic", "direct", "gate", "signal", "tiny", "tokens"):
        yield Path("detection") / (name + ".py")
    for name in ("__init__", "vocabulary"):
        yield Path("matchbox") / (name + ".py")
    for name in ("small-distilled", "small-labels"):
        for ext in ("json", "npz"):
            yield Path("models/detection") / (name + "." + ext)


def pack(out):
    for key in ("student", "labels"):
        load_tiny(key)
    files = list(sources())
    temp = out.with_suffix(".partial")
    out.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for src in files:
            if src.is_symlink() or not src.resolve().is_relative_to(Path.cwd()):
                raise ValueError("Unexpected file")
            z.write(src, src.as_posix())
        z.writestr("README.md", DOC)
        z.writestr("requirements.txt", "numpy==2.2.6\nscipy==1.17.1\n")
    with ZipFile(temp) as z:
        expected = {p.as_posix() for p in files} | {"README.md", "requirements.txt"}
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("Unexpected archive contents")
        if not all(z.read(str(p)) == p.read_bytes() for p in files):
            raise ValueError("Source changed")
    temp.replace(out)
    print(out, out.stat().st_size, digest(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    pack(p.parse_args().out)


if __name__ == "__main__":
    main()
