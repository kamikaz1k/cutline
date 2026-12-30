"""Export the locked 20 ms Nemotron checkpoint for Cutline's streaming Metal path.

From the repo root, with the offline evaluation environment:
PYTHONPATH=.:.phonemeenv:src ../lfm-audio-inference-lab/.venv/bin/python podcasts/Scripts/pack-cadence.py
"""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_audio.stt.models.nemotron_asr.audio import _padded_window, mel_filters
import numpy as np

from detection.cadence.artifacts import LOCK, locked
from detection.cadence.paths import digest
from detection.cadence.predict import load
from detection.fast import CachedEncoder

OUT = Path(__file__).resolve().parents[2] / "artifacts/podcasts/paired/NemoRapid.bin"


def main():
    settings = [s for s in locked()["settings"] if s["hop"] == 20 and s["tier"] == "primary"]
    assert [s["ms"] for s in settings] == [100, 250, 500] and {s["name"] for s in settings} == {"step8"}
    rules = [{k: s[k] for k in ("ms", "mode", "threshold", "smooth", "penalty", "extension")} for s in settings]
    net, params = load("step8")  # verifies the training receipt and all 25 tuned files
    cached = CachedEncoder(net)
    loc = {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".partial")
    with tmp.open("wb") as f:
        def add(key, value, dtype=np.float16):
            arr = np.ascontiguousarray(value)
            assert key not in loc and arr.dtype == dtype, (key, arr.dtype)
            f.write(bytes(-f.tell() % 256))
            loc[key] = [f.tell(), arr.nbytes, *arr.shape]
            f.write(memoryview(arr).cast("B"))

        for name, value in sorted(tree_flatten(net.encoder.parameters())):
            # Precompute the updated relative projections just as CachedEncoder does.
            if ".linear_pos." in name:
                continue
            if name == "pre_encode.out.weight":
                value = value.reshape(1024, 256, 17).transpose(0, 2, 1).reshape(1024, 4352)
            add("encoder." + name, value)
        for i, pos in enumerate(cached.pos):
            add(f"position.{i}", pos.transpose(0, 2, 1, 3).reshape(57, 1024))
        for k, v in sorted(params.items()):
            add("head." + k, v, np.float32)
        add("hann", _padded_window(net.preprocessor_config).astype(mx.float32), np.float32)
        add("mel", mel_filters(16000, 512, 128, norm="slaney", mel_scale="slaney").astype(mx.float32), np.float32)
        f.write(bytes(-f.tell() % 16384))
    with tmp.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    meta = dict(version=2, checkpoint="step8", selection=digest(LOCK), rules=rules,
                sha256=sha, size=tmp.stat().st_size, tensors=loc)
    manifest = OUT.with_suffix(".json.partial")
    manifest.write_text(json.dumps(meta, separators=(",", ":"), allow_nan=False))
    tmp.replace(OUT)
    manifest.replace(OUT.with_suffix(".json"))
    print("weights", meta["size"], "arrays", len(loc), "sha256", sha, "index", digest(OUT.with_suffix(".json")))


if __name__ == "__main__":
    main()
