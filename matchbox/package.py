"""Freeze a validation-selected checkpoint and the two serving presets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from .export import export
from .stream import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--selection", type=Path, default=Path("artifacts/matchbox/validation/selection.json")
    )
    p.add_argument("--output", type=Path, default=Path("models/matchbox/detector.pt"))
    p.add_argument("--assets", type=Path, default=Path("apple/Assets"))
    args = p.parse_args()
    selection = json.loads(args.selection.read_text())
    preview = selection["preview"]
    path = Path("models/matchbox") / (preview["model"] + ".pt")
    if path.resolve() == args.output.resolve():
        p.error("Keep the original training checkpoint separate")
    if preview.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != preview["sha256"]:
        p.error("Model changed after calibration")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["right"] != preview["right"]:
        p.error("Wrong model for these validation scores")
    if selection.get("quiet") is None:
        p.error("No stricter preset met the development ceiling")
    for name in ("preview", "quiet"):
        record = selection[name]
        if record["model"] != preview["model"] or record["views"] != preview["views"]:
            p.error("Preset checkpoints differ")
        Policy(**record["policy"])
    checkpoint.update(
        policies={k: selection[k]["policy"] for k in ("preview", "quiet")},
        views=preview["views"],
        source_checkpoint=path.name,
        source_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    shutil.copyfile(args.selection, args.output.with_suffix(".json"))
    export(args.output, args.assets, preview["views"])


if __name__ == "__main__":
    main()
