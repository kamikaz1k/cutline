"""Pack the existing int4 MLX tensors, not the training framework, for the iPhone."""
import hashlib
import json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_audio.stt.models.nemotron_asr.audio import _padded_window, mel_filters

from detection.compress import load_reduced
from detection.fast import CachedEncoder
from detection.nemotron import pieces
from detection.direct import load_head
from detection.staged import load_rule
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/podcasts/paired"
STEM = "NemoStream"


def main():
    net = load_reduced(4)
    fast = CachedEncoder(net)
    head, _ = load_head()
    rule = load_rule()
    loc = {}
    target = OUT / (STEM+".bin")
    tmp = target.with_suffix(".partial")
    with tmp.open("wb") as output:
        def add(key, x):
            arr = np.ascontiguousarray(x)
            assert key not in loc and arr.dtype in (np.float16, np.float32, np.uint32)
            output.write(bytes(-output.tell() % 256))
            loc[key] = [output.tell(),arr.nbytes,*arr.shape]
            output.write(arr.tobytes())
        for name, value in sorted(tree_flatten(net.parameters())):
            # Position projection is independent of audio. Keep MLX's exact
            # output for distances 56...0, instead of 24 matrices.
            if ".linear_pos." in name:
                continue
            if name == "encoder.pre_encode.out.weight":
                # Convert the original [channel,frequency] input to [frequency,channel].
                value = value.reshape(1024,256,17).transpose(0,2,1).reshape(1024,4352)
            add(name, value)
        for i,v in enumerate(fast.pos):
            add(f"position.{i}", v.transpose(0,2,1,3).reshape(57,1024))
        for k,v in sorted(head.items()):
            add("head."+k,v.astype(np.float32))
        add("hann", _padded_window(net.preprocessor_config).astype(mx.float32))
        add("mel", mel_filters(16000,512,128,norm="slaney",mel_scale="slaney").astype(mx.float32))
        p, (h, c) = net.decoder(None,None)
        add("initial.pred",net.joint.pred(p.astype(mx.float16)).astype(mx.float16))
        for i in (0,1):
            add(f"initial.h.{i}",h[i].astype(mx.float16))
            add(f"initial.c.{i}",c[i].astype(mx.float16))
        output.write(bytes(-output.tell() % 16384))
    digest = hashlib.file_digest(tmp.open("rb"),"sha256").hexdigest()
    tokens = pieces(net)
    assert len(tokens) == 13087 and net.max_symbols == 10
    index = dict(version=1, sha256=digest, size=tmp.stat().st_size, tensors=loc,
                 vocabulary=tokens, rule=vars(rule))
    tmp.replace(target)
    target.with_suffix(".json").write_text(json.dumps(index,separators=(",",":"),allow_nan=False))
    print("weights",index["size"],"arrays",len(loc),"tokens",len(tokens),"sha256",digest)


if __name__ == "__main__":
    main()
