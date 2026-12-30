"""Challenge a tuned detector with future PCM replacements before it sees a user file."""

import numpy as np

from .artifacts import LOCK, locked
from .predict import hidden, load_head
from .shared import ROOT, digest, write


def check(model, tier):
    import mlx.core as mx

    from ..bird_batch import logits, margins
    from ..nemotron import mel

    (cfg,) = (
        c
        for c in locked()["settings"]
        if c["tier"] == tier and c["ms"] == model.delay and c["name"].startswith("tuned")
    )
    net = model.detector.encoder.net
    head = load_head(cfg["name"])
    # No timestamps or held-out audio needed. Include first frame, steady
    # state after the 56-key context and abrupt changes at frame boundaries.
    n = 72
    lengths = (1, 2, 3, 7, 16, 40, 57, 68)
    rng = np.random.default_rng(38020)
    raw = rng.normal(0, 0.12, n * 1280).astype("f")
    waves = [raw]
    for count in lengths:
        left = (20 + 80 * (count - 1)) * 16
        copy = raw.copy()
        copy[left:] = rng.normal(0.03, 0.23, len(copy) - left)
        waves.append(copy)
    batch = mx.concatenate([mel(net, v, n) for v in waves], 0)
    y, _ = net.encoder.pre_encode(batch, mx.full((len(waves),), n * 8, dtype=mx.int32))
    x = y[:, :n, :].astype(mx.float16)
    acts = hidden(net, x)
    z = margins(logits(head, acts.astype(mx.float32)))
    stats = {}
    for key, val in [("subsampler", x), ("encoder", acts), ("classifier", z)]:
        arr = np.asarray(val)
        assert arr.shape[:2] == (len(waves), n) and np.isfinite(arr).all()
        for j, c in enumerate(lengths, 1):
            np.testing.assert_array_equal(arr[j, :c], arr[0, :c])
            assert not np.array_equal(arr[j, c:], arr[0, c:])
        stats[key] = sum(lengths)
    assert model.detector.clock == 20
    data = {
        "lock": digest(LOCK),
        "name": cfg["name"],
        "frames": n,
        "counts": lengths,
        "identical": stats,
    }
    write(ROOT / (cfg["name"] + "-pcm-check.json"), data)
    return data
