"""Build a self-contained PyTorch check with synthetic inputs. Nothing is uploaded."""

from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .bird_io import WEIGHTS, digest, read

LAUNCHER = '''"""Benchmark a disposable clone on generated noise only."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from detection.bird_port_check import check, profile
from detection.bird_torch import Trainable

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batches", type=int, default=0)
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if not 0 <= args.batches <= 100:
        p.error("Choose between 0 and 100 batches")
    torch.manual_seed(43067)
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="cutline-") as tmp:
        with ZipFile(sys.argv[0]) as z:
            for name in {names!r}:
                Path(tmp, name).write_bytes(z.read("weights/" + name))
        config = Path(tmp, "detector.json")
        model = Trainable(config).to(args.device)
        report = check(model, config, args.device)
        if args.batches:
            report["synthetic"] = profile(model, args.device, args.batches)
        print(json.dumps(report, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
'''

GUIDE = """# Cutline · PyTorch compatibility check

This package contains the tuned Earlybird weights, model code and upstream notices.
It uses random inputs only. Run in a Python 3.11 environment with NumPy and PyTorch.
The reference Mac environment uses torch 2.8.0 and numpy 2.2.6.

```sh
python -I cutline-torch-check.zip
python -I cutline-torch-check.zip --device cuda --batches 100
```

The default checks prefix invariance, gradients on the final two blocks and head,
and exact conversion back to the original weight arrays. An optional timing run
takes one warm-up step then the requested number of disposable optimizer steps.
It uses one batch of four 64-tick clips per update. It exercises FP32 training
with synthetic noise, without reading audio, opening a network connection or
retaining any updates. The fixed shapes, lack of data loading and one update
per batch make this a system check only. It cannot measure detection accuracy,
live inference latency, or the cost of an end-to-end training run.

The model is a derivative of Earlybird-29M by Sahil Mahendrakar and Moonshine.
See LICENSE and NOTICE. Keep the weights private for research.
"""


def build():
    from .bird_data import PILOT

    cfg = read(WEIGHTS / "detector.json")
    names = ["detector.json", cfg["head"], cfg["encoder_file"]]
    assert all(name == Path(name).name for name in names)
    assert digest(WEIGHTS / names[1]) == cfg["sha256"]
    assert digest(WEIGHTS / names[2]) == cfg["encoder_sha256"]
    files = {"__main__.py": LAUNCHER.format(names=names).encode(), "README.md": GUIDE.encode()}
    for module in [
        "__init__",
        "bird_torch",
        "bird_head",
        "bird_spec",
        "bird_io",
        "bird_policy",
        "bird_port_check",
        "head",
    ]:
        file = f"detection/{module}.py"
        files[file] = Path(file).read_bytes()
    for name in ("LICENSE", "NOTICE"):
        files[name] = (WEIGHTS.parent / "earlybird" / name).read_bytes()
    for name in names:
        files["weights/" + name] = (WEIGHTS / name).read_bytes()
    dst = PILOT / "cutline-torch-check.zip"
    with ZipFile(dst, "w", compression=ZIP_STORED) as z:
        for name, data in files.items():
            z.writestr(ZipInfo(name), data)
    with ZipFile(dst) as z:
        assert z.testzip() is None and set(z.namelist()) == files.keys()
        assert all(z.read(name) == data for name, data in files.items())
    print(dst, dst.stat().st_size, digest(dst))


if __name__ == "__main__":
    build()
