"""Save exactly the fp16 encoder arrays used by live inference, plus the detector head."""

from pathlib import Path

import mlx.core as mx
import numpy as np

from .bird_encoder import load_weights
from .bird_io import WEIGHTS, digest, read


def save_encoder(weights, path):
    front, layers = weights
    values = {f"input.{k}": np.asarray(v) for k, v in front.items()}
    for i, layer in enumerate(layers):
        values.update({f"{i}.{k}": np.asarray(v) for k, v in layer.items()})
    np.savez(path, **values)
    return {"encoder_file": path.name, "encoder_sha256": digest(path)}


def restore_encoder(folder, config):
    path = Path(folder) / config["encoder_file"]
    if digest(path) != config["encoder_sha256"]:
        raise ValueError("Encoder package changed")
    with np.load(path, allow_pickle=False) as f:

        def group(label):
            return {k.split(".", 1)[1]: mx.array(f[k]) for k in f if k.startswith(label + ".")}

        front = group("input")
        layers = [group(str(i)) for i in range(6)]
    assert all(len(q) == 8 for q in layers) and len(front) == 6
    mx.eval(front, layers)
    return front, layers


def build(run):
    from .earlybird_corpus import write

    cfg = WEIGHTS / f"candidate-{run:02d}.json"
    config = read(cfg)
    if "encoder_file" in config:
        restore_encoder(WEIGHTS, config)
    else:
        weights = load_weights()
        path = WEIGHTS / "speech-f16.npz"
        data = save_encoder(weights, path)
        restored = restore_encoder(WEIGHTS, data)
        for a, b in zip([weights[0], *weights[1]], [restored[0], *restored[1]], strict=True):
            assert a.keys() == b.keys() and all(
                np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a
            )
        config.update(data)
        write(cfg, config)
    sizes = [(WEIGHTS / config[k]).stat().st_size for k in ["encoder_file", "head"]]
    print("Ready", run, sizes, sum(sizes), flush=True)


if __name__ == "__main__":
    import sys

    for v in sys.argv[1:]:
        build(int(v))
