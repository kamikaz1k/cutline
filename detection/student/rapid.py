"""Frozen 20 ms Nemotron teacher inference. Reads only retained training prefixes."""

import argparse
import time

import numpy as np

from ..cadence.artifacts import weights
from ..cadence.front import dequantize
from ..cadence.predict import hidden, load, margins, parity
from ..nemotune.predict import batches
from .shared import C20, ROOT, Path, cache, digest, publish, source, stamp, write


def run(limit=2048, rest=0.06):
    import mlx.core as mx

    start = time.monotonic()
    idx, rows, lens, order = source("train")
    base = C20 / "train"
    dest = ROOT / "train-rapid"
    stamp(dest, dict(index=digest(base / "index.json"), model=weights("step8", False)[1],
                     program=digest(Path(__file__))))
    net, params = load("step8")
    print("Training-only causal check", parity(net, params))
    # Fixed, input-independent coordinates for a separate intermediate-state ablation.
    rng = np.random.default_rng(31897)
    channels = [mx.array(sorted(rng.choice(1024, 64, replace=False).tolist())) for _ in range(2)]

    def hint(h, ix):
        z = mx.fast.layer_norm(h.astype(mx.float32), None, None, 1e-5)
        return mx.clip(mx.round(mx.take(z, ix, axis=-1) * 24), -127, 127).astype(mx.int8)

    parts = []
    count = 0
    for i, part in enumerate(idx["parts"]):
        path = base / part["file"]
        ids = order[count : count + part["clips"]]
        sizes = lens[ids] * 4

        def produce():
            assert path.name == f"prefix-{i:03d}.npz" and digest(path) == part["sha256"]
            with np.load(path, allow_pickle=False) as f:
                assert np.array_equal(f["lengths"] * 4, sizes)
                v = dequantize(f["q"], f["s"])
            chunks, states = [], []
            for ptr, valid in batches(sizes, limit):
                fast, slow = hidden(net, mx.array(v[ptr]))
                scores = margins(params, fast, slow).astype(mx.float16)
                states20 = mx.concatenate((hint(fast, channels[0]),
                         mx.repeat(hint(slow[..., 1024:2048], channels[1]), 4, axis=1)), -1)
                mx.eval(scores, states20)
                chunks.append(np.asarray(scores)[valid])
                states.append(np.asarray(states20)[valid])
                if rest:
                    time.sleep(rest)
            z, h = np.concatenate(chunks), np.concatenate(states)
            assert z.shape == (len(v), 15, 5) and h.shape == (len(v), 128)
            return dict(rapid=z, rapid_hint=h, lengths=sizes)

        parts.append(cache(dest / f"rapid-{i:03d}.npz", produce))
        count += len(ids)
        print(i + 1, "/", len(idx["parts"]), count, "/", len(rows), "sec", round(time.monotonic() - start, 1))
        publish(rapid=count, ntrain=len(rows), rapid_parts=i + 1, parts=len(idx["parts"]))
    assert count == 30768
    write(dest / "index.json", dict(parts=parts, frames=idx["frames"], count=count))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument("--rest", type=float, default=0.06)
    run(**vars(p.parse_args()))
