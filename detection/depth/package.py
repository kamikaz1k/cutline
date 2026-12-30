"""Build and load independent, decoder-free detectors. No teachers at inference."""

import argparse
from pathlib import Path

import numpy as np

from . import DEPTHS, LAYOUT, SNAPS
from .common import CAD, ROOT, read, sha, write

STORE = Path("models/detection/nemotron-depth")
TAGS = tuple(f"d{n:02d}-e{e:02d}" for n in DEPTHS for e in SNAPS)
CONFIG = STORE.parent / "nemotron-3.5-asr-streaming-0.6b/config.json"
ORIGINAL = STORE.parent / "encoder-4.safetensors"


def depth(tag):
    assert tag in TAGS
    return int(tag[1:3])


def path(tag, bits=4):
    assert bits in (4, 16) and tag in TAGS
    return STORE / f"{tag}-w{bits}.safetensors"


def make(conf, bits):
    import mlx.core as mx
    from mlx import nn
    from mlx_audio.stt.models.nemotron_asr.nemotron_asr import Conformer, ModelConfig

    from ..compress import reduce

    class Compact(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = ModelConfig.from_dict(conf).config
            self.preprocessor_config = cfg.preprocessor
            self.encoder = Conformer(cfg.encoder)

    mx.set_cache_limit(240 * 1024**2)
    assert conf["encoder"]["n_layers"] in DEPTHS
    assert conf["preprocessor"]["normalize"] == "NA" and not conf["encoder"]["xscaling"]
    assert [56, 0] in conf["encoder"]["att_context_size"]
    net = Compact()
    net.set_dtype(mx.float16)
    if bits == 4:
        net = reduce(net, 4, initialize=False)
    else:
        assert bits == 16
    net.eval()
    return net


def source(tag):
    receipt = read(ROOT / f"{tag}.json")
    folder = ROOT / receipt["folder"]
    assert (
        folder.name == "run-" + receipt["recipe"][:14]
        and sha(folder / "worker.zip") == receipt["recipe"]
    )
    assert len(receipt["changes"]) == depth(tag) and min(receipt["changes"]) > 0
    assert len(receipt["weights"]) == depth(tag) + 1
    return folder, receipt["weights"]


def write_package(tag, bits, dest, folder, weights, srcname=None):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from ..compress import reduce

    n = depth(tag)
    split, taps = LAYOUT[n]
    srcname = srcname or tag
    dest.parent.mkdir(exist_ok=True, parents=True)
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    prior = read(ORIGINAL.with_suffix(".json"))
    assert (
        prior["bits"] == 4
        and sha(ORIGINAL) == prior["sha256"]
        and sha(CONFIG) == prior["config"]
    )
    config = read(CONFIG)
    cfg = {
        "preprocessor": config["preprocessor"],
        "encoder": dict(config["encoder"], n_layers=n),
    }
    net = make(cfg, 16)
    # Only the convolutional front end is reused. Its weights have never been quantized.
    original = mx.load(str(ORIGINAL))
    prefix = "encoder.pre_encode."
    front = [
        (key[len(prefix) :], v) for key, v in original.items() if key.startswith(prefix)
    ]
    assert front
    net.encoder.pre_encode.load_weights(front, strict=True)
    mx.eval(net.encoder.pre_encode.parameters())
    del original, front
    for i, layer in enumerate(net.encoder.layers):
        prefix = f"layers.{i}."
        f = folder / f"{srcname}-layer{i + 1:02d}.npz"
        assert sha(f) == weights[f.name]
        with np.load(f, allow_pickle=False) as z:
            assert len(z.files) == 26 and all(k.startswith(prefix) for k in z)
            layer.load_weights(
                [(k[len(prefix) :], mx.array(z[k], dtype=mx.float16)) for k in z],
                strict=True,
            )
        mx.eval(layer.parameters())
    f = folder / f"{srcname}-head.npz"
    assert sha(f) == weights[f.name]
    with np.load(f, allow_pickle=False) as z:
        h = {"detector." + k: mx.array(z[k]) for k in z}
    if bits == 4:
        net = reduce(net, 4)
    params = dict(tree_flatten(net.parameters()))
    assert all(k.startswith("encoder.") for k in params)
    assert h["detector.out.weight"].shape == (90, 192)
    counts = {
        "frontend": sum(
            v.nbytes for k, v in params.items() if k.startswith("encoder.pre_encode.")
        ),
        "encoder": sum(
            v.nbytes for k, v in params.items() if k.startswith("encoder.layers.")
        ),
        "classifier": sum(v.nbytes for v in h.values()),
    }
    assert sum(counts.values()) == sum(v.nbytes for v in (params | h).values())
    tmp = dest.with_suffix(".new.safetensors")
    mx.save_safetensors(str(tmp), params | h)
    tmp.replace(dest)
    meta = {
        "name": tag,
        "config": cfg,
        "depth": n,
        "split": split,
        "taps": list(taps),
        "bits": bits,
        "sha256": sha(dest),
        "file_bytes": dest.stat().st_size,
        "weight_bytes": counts,
        "source": weights,
        "front": prior["sha256"],
        "recipe": sha(Path(__file__)),
    }
    write(dest.with_suffix(".json"), meta)
    print(tag, bits, counts, round(meta["file_bytes"] / 1e6, 3), "MB", flush=True)


def load_file(p):
    import mlx.core as mx

    from ..compress import weight_bytes

    meta = read(p.with_suffix(".json"))
    assert sha(p) == meta["sha256"] and p.stat().st_size == meta["file_bytes"]
    n = depth(meta["name"])
    assert meta["depth"] == n == meta["config"]["encoder"]["n_layers"]
    assert (meta["split"], tuple(meta["taps"])) == LAYOUT[n]
    z = mx.load(str(p))
    net = make(meta["config"], meta["bits"])
    net.load_weights(
        [(k, v) for k, v in z.items() if k.startswith("encoder.")], strict=True
    )
    params = {
        k.removeprefix("detector."): v
        for k, v in z.items()
        if k.startswith("detector.")
    }
    assert params["fast.weight"].shape == (192, 1024) and params[
        "out.weight"
    ].shape == (90, 192)
    assert weight_bytes(net) + sum(v.nbytes for v in params.values()) == sum(
        meta["weight_bytes"].values()
    )
    if meta.get("half_head"):
        assert all(v.dtype == mx.float16 for v in params.values())
        params = {k: v.astype(mx.float32) for k, v in params.items()}
    mx.eval(net.parameters(), params)
    net.eval()
    return net, params


def half_path(src):
    return src.with_name(src.stem + "-half.safetensors")


def half_head(src):
    import mlx.core as mx

    dest = half_path(src)
    meta = read(src.with_suffix(".json"))
    assert meta["depth"] == 6 and meta["bits"] == 4 and sha(src) == meta["sha256"]
    if dest.exists():
        stamp = read(dest.with_suffix(".json"))
        assert stamp["derived_from"] == meta["sha256"] and stamp["sha256"] == sha(dest)
        return dest
    weights = mx.load(str(src))
    old = meta["sha256"]
    for k in weights:
        if k.startswith("detector."):
            assert weights[k].dtype == mx.float32
            weights[k] = weights[k].astype(mx.float16)
    tmp = dest.with_suffix(".new.safetensors")
    mx.save_safetensors(str(tmp), weights)
    tmp.replace(dest)
    meta["weight_bytes"]["classifier"] //= 2
    meta.update(
        half_head=True,
        derived_from=old,
        sha256=sha(dest),
        file_bytes=dest.stat().st_size,
    )
    write(dest.with_suffix(".json"), meta)
    print("Half classifier", dest.name, meta["file_bytes"], flush=True)
    return dest


def package(tag, bits=4):
    dest = path(tag, bits)
    folder, weights = source(tag)
    if dest.exists():
        stamp = read(dest.with_suffix(".json"))
        assert (
            stamp["name"] == tag
            and stamp["source"] == weights
            and sha(dest) == stamp["sha256"]
        )
        return dest
    write_package(tag, bits, dest, folder, weights)
    return dest


def smoke():
    """Exercise loading with the previous training files before the new weights arrive."""
    f = CAD / read(CAD / "run.json")["folder"]
    dest = ROOT / "preflight" / "mechanics.safetensors"
    if not dest.exists():
        write_package("d06-e08", 4, dest, f, read(f / "local.json"), "step8")
    a, b = load_file(dest)
    print(len(a.encoder.layers), len(b), "preflight only. Outside the detector store.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=(*TAGS, "smoke"))
    p.add_argument("--bits", type=int, default=4)
    a = p.parse_args()
    if a.tag == "smoke":
        smoke()
    else:
        load_file(package(a.tag, a.bits))
