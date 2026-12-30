"""Keep only the first 16 quantized encoder layers and the development-selected head."""

import json
from pathlib import Path

import numpy as np

from .direct import digest
from .staged import StagedRule, StagedSignals

DEST = Path("models/detection")
WEIGHTS = "encoder-16layer-4.safetensors"
SELECTION = "branch-selection.json"
CANDIDATES = {"bplain": "branch-labels", "bteach": "branch-teacher"}


def config_for(raw):
    encoder = raw["encoder"]
    if (
        raw["preprocessor"]["normalize"] != "NA"
        or encoder["n_layers"] != 24
        or encoder["d_model"] != 1024
        or encoder["xscaling"]
        or [56, 0] not in encoder["att_context_size"]
    ):
        raise ValueError("Unexpected base encoder")
    return dict(preprocessor=raw["preprocessor"], encoder=dict(encoder, n_layers=16))


def make(config):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_audio.stt.models.nemotron_asr.nemotron_asr import ModelConfig, Conformer
    from .compress import reduce

    class Short(nn.Module):
        def __init__(self, config):
            super().__init__()
            cfg = ModelConfig.from_dict(config).config
            self.preprocessor_config = cfg.preprocessor
            self.encoder = Conformer(cfg.encoder)

    if config["encoder"]["n_layers"] != 16:
        raise ValueError("Expected 16 encoder layers")
    mx.set_cache_limit(512 * 1024**2)
    net = Short(config)
    net.set_dtype(mx.float16)
    return reduce(net, 4, initialize=False)


def save():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from .compress import weight_bytes
    from .corpus import MODEL, write

    source = DEST / "encoder-4.safetensors"
    raw = MODEL / "config.json"
    path = DEST / WEIGHTS
    meta = path.with_suffix(".json")
    if meta.exists() or path.exists():
        raise FileExistsError("Refusing to replace the compact encoder")
    full = json.loads(source.with_suffix(".json").read_text())
    if full["bits"] != 4 or full["sha256"] != digest(source) or full["config"] != digest(raw):
        raise ValueError("Compressed source has changed")
    config = config_for(json.loads(raw.read_text()))
    net = make(config)
    keys = [k for k, _ in tree_flatten(net.parameters())]
    if not keys or not all(k.startswith("encoder.") for k in keys):
        raise ValueError("Unexpected parameters in compact model")
    tensors = mx.load(str(source))
    net.load_weights([(k, tensors[k]) for k in keys], strict=True)
    mx.eval(net.parameters())
    size = weight_bytes(net)
    if size >= full["bytes"] * 0.75:
        raise ValueError("Unexpected compact footprint")
    temp = path.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(temp), dict(tree_flatten(net.parameters())))
    temp.replace(path)
    rec = dict(
        config=config,
        bits=4,
        bytes=size,
        file_bytes=path.stat().st_size,
        source=full["sha256"],
        sha256=digest(path),
    )
    write(meta, rec)
    print("Saved", path.name, size, "weight bytes", flush=True)


def load_encoder(folder=DEST):
    import mlx.core as mx
    from .compress import weight_bytes

    path = folder / WEIGHTS
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["bits"] != 4 or meta["sha256"] != digest(path):
        raise ValueError("Compact encoder has changed")
    net = make(meta["config"])
    net.load_weights(str(path), strict=True)
    mx.eval(net.parameters())
    net.eval()
    if weight_bytes(net) != meta["bytes"]:
        raise ValueError("Compact parameter count changed")
    return net


def load_settings(folder=DEST):
    pick = json.loads((folder / SELECTION).read_text())
    name = pick["name"]
    key = pick["selected"]
    if CANDIDATES.get(key) != name:
        raise ValueError("Unexpected compact head")
    config = folder / (name + ".json")
    weights = config.with_suffix(".npz")
    item = json.loads(config.read_text())
    if (
        digest(config) != pick["settings"][key]
        or item["variant"] != key
        or digest(weights) != item["numpy"]
    ):
        raise ValueError("Compact head has changed")
    with np.load(weights, allow_pickle=False) as z:
        params = dict(z)
    if params["mean"].shape != (1024,):
        raise ValueError("Expected a single 1024-channel layer")
    return params, StagedRule(**item["rule"])


def quantize_last(frame):
    h = np.asarray(frame, dtype=np.float32)
    if h.shape != (1024,):
        raise ValueError("Missing compact encoder state")
    s = np.maximum(np.abs(h).max(keepdims=True) / 127, 1e-6)
    return np.rint(h / s) * s.astype(np.float16).astype(np.float32)


class CompactDetector:
    def __init__(self, net, params, rule, fast):
        from .live import Stream

        self.stream = Stream(net, None, 1, fast)
        self.pipe = StagedSignals((params, {}), "staged", rule)

    def step(self, block):
        taps = []
        self.stream.step(block, taps=taps)
        frame = quantize_last(np.asarray(taps[-1])[0, 0])
        return self.pipe.push(frame)


def factory(net, settings, reference=False):
    from .fast import CachedEncoder

    fast = None if reference else CachedEncoder(net)
    return lambda: CompactDetector(net, *settings, fast)


if __name__ == "__main__":
    save()
    load_encoder()
    load_settings()
    print("Verified shortened encoder and head")
