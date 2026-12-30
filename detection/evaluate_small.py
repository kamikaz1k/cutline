"""Replay locked small models on the same test recordings with no threshold search."""

import argparse
import json
import numpy as np
import torch

from .corpus import ROOT, digest
from .fit import MODELS, setup, output_summary
from .gate import Rule
from .small_data import Acoustic
from .tiny_student import Small, predict
from .curve import sweep
from .tiny import FILES


def read(p):
    return json.loads(p.read_text())


def frozen(name, device):
    path = MODELS / (name + ".pt")
    out = ROOT / name
    meta = read(out / "selection.json")
    lock = read(out / "locked.json")
    if (
        lock != read(path.with_suffix(".json"))
        or lock["source"] != digest(path)
        or lock["numpy"] != digest(path.with_suffix(".npz"))
        or meta["digest"] != lock["source"]
    ):
        raise ValueError("Settings or checkpoint changed")
    for split in ("train", "dev"):
        if meta["inputs"][split] != digest(ROOT / (split + ".jsonl")):
            raise ValueError("Inputs changed since training")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["selection"] != meta["best"] or data["args"] != meta["training"]:
        raise ValueError("Checkpoint provenance mismatch")
    net = Small(data["args"]["dropout"])
    net.load_state_dict(data["state"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as w:
        for key, x in net.state_dict().items():
            np.testing.assert_array_equal(w[key], x.numpy())
    return net.eval().to(device), meta, lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=("cpu", "mps"))
    p.add_argument("--modes", choices=list(FILES), nargs="+", default=list(FILES))
    args = p.parse_args()
    setup(args.device)
    runs = {}
    for mode in args.modes:
        name = FILES[mode]
        net, info, settings = frozen(name, args.device)
        if settings["mode"] != mode:
            raise ValueError("Incorrect snapshot")
        runs[mode] = (name, net, info, settings)
    for split in ("dev", "test"):
        data = Acoustic(split)
        for mode, (name, net, info, settings) in runs.items():
            out = ROOT / name
            pred = predict(data, net, args.device, frame_cap=info["training"]["frames"])
            if split == "dev":
                y = np.load(out / "dev-margins.npy", allow_pickle=False)
                np.testing.assert_allclose(pred, y, rtol=0.0005, atol=0.002)
                pred = y
            np.save(out / (split + "-verified.npy"), pred)
            sweep(split, name)
            output_summary(
                data,
                pred,
                {mode: Rule(**settings["rule"]), mode + "strict": Rule(**settings["strict"])},
                split,
            )


if __name__ == "__main__":
    main()
