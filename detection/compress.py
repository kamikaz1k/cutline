"""Convert only the streaming encoder's dense weights. Retain the classifier and decoder."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .corpus import MODEL, ROOT, digest, write
from . import nemotron as engine

DEST = Path("models/detection")


def weight_bytes(net):
    return sum(int(v.nbytes) for _, v in tree_flatten(net.parameters()))


def reduce(net, bits, initialize=True):
    if bits not in (4, 8):
        raise ValueError("Supported encoder bit depths are 4 and 8")
    # A unit-width, ungrouped convolution is a linear transform on each frame.
    for layer in net.encoder.layers:
        for key in ("pointwise_conv1", "pointwise_conv2"):
            conv = getattr(layer.conv, key)
            out, k, dim = conv.weight.shape
            if k != 1 or conv.groups != 1:
                raise ValueError("Unexpected pointwise kernel")
            linear = nn.Linear(dim, out, bias="bias" in conv)
            linear.weight = conv.weight[:, 0, :]
            if "bias" in conv:
                linear.bias = conv.bias
            setattr(layer.conv, key, linear)

    def condition(name, layer):
        return name.startswith("layers.") and isinstance(layer, nn.Linear)

    nn.quantize(net.encoder, group_size=64, bits=bits, class_predicate=condition)
    if not isinstance(net.encoder.layers[0].feed_forward1.linear1, nn.QuantizedLinear):
        raise ValueError("No quantized projections")
    net.eval()
    if initialize:
        mx.eval(net.parameters())
    return net


def save(bits):
    start = time.monotonic()
    path = DEST / f"encoder-{bits}.safetensors"
    meta = path.with_suffix(".json")
    if meta.is_file() or path.exists():
        raise FileExistsError("Refusing to replace a saved encoder")
    net = engine.load()
    old = weight_bytes(net)
    reduce(net, bits)
    size = weight_bytes(net)
    if size / old > ({4: 0.45, 8: 0.7}[bits]):
        raise ValueError("Weights not compressed as expected")
    temp = path.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(temp), dict(tree_flatten(net.parameters())))
    temp.replace(path)
    rec = dict(
        bits=bits,
        bytes=size,
        fp16_bytes=old,
        file_bytes=path.stat().st_size,
        sha256=digest(path),
        source=digest(MODEL / "model.safetensors"),
        config=digest(MODEL / "config.json"),
        seconds=time.monotonic() - start,
    )
    write(meta, rec)
    print(rec, flush=True)


def load_reduced(bits):
    from mlx_audio.stt.models.nemotron_asr.nemotron_asr import Model, ModelConfig

    mx.set_cache_limit(512 * 1024**2)
    path = DEST / f"encoder-{bits}.safetensors"
    rec = json.loads(path.with_suffix(".json").read_text())
    config = MODEL / "config.json"
    if rec["bits"] != bits or rec["sha256"] != digest(path) or rec["config"] != digest(config):
        raise ValueError("Compressed model has changed")
    net = Model(ModelConfig.from_dict(json.loads(config.read_text())))
    net.set_dtype(mx.float16)
    reduce(net, bits, initialize=False)
    net.load_weights(str(path), strict=True)
    mx.eval(net.parameters())
    net.eval()
    if weight_bytes(net) != rec["bytes"]:
        raise ValueError("Rehydrated model size mismatch")
    return net


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bits", type=int, choices=(4, 8))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if not args.verify_only:
        save(args.bits)
    begin = time.monotonic()
    net = load_reduced(args.bits)
    verification = dict(
        seconds=time.monotonic() - begin,
        weight_bytes=weight_bytes(net),
        peak_mib=mx.get_peak_memory() / 2**20,
    )
    print("Verified", verification, flush=True)
    write(ROOT / f"compress-{args.bits}.json", verification)


if __name__ == "__main__":
    main()
