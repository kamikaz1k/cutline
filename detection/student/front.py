"""Encode only 20 ms training prefixes. No transcript, PCM, path or validation columns."""

import argparse
import time

import numpy as np

from ..bird_data import phones
from ..bird_io import WEIGHTS
from ..cadence.front import quantize
from ..earlybird_corpus import pcm
from .shared import C20, ROOT, SPEECH, Path, cache, digest, publish, read, source, stamp, write


def weights(path=SPEECH):
    import mlx.core as mx

    if path == SPEECH:
        assert digest(path) == read(WEIGHTS / "detector.json")["encoder_sha256"]
    with np.load(path, allow_pickle=False) as f:
        def collect(key):
            return {k[len(key):]: mx.array(f[k]) for k in f if k.startswith(key)}
        w = collect("input.")
        layers = [collect(f"{i}.") for i in range(6)]
        assert len(w) == 6 and all(len(l) == 8 for l in layers)
    mx.eval(w, layers)
    return w, layers


def audio_batch(rows, sizes):
    x = np.zeros((len(rows), int(max(sizes)) * 320), np.float32)
    for y, row in zip(x, rows, strict=True):
        v = pcm(row)
        y[:len(v)] = v
    return x.reshape(len(rows), -1, 320)


def groups(sizes, limit):
    start = 0
    while start < len(sizes):
        batch = slice(start, min(len(sizes), start + max(1, limit // int(max(sizes)))))
        length = sizes[batch]
        yield batch, np.arange(length.max())[None, :] < length[:, None]
        start = batch.stop


def reference(net, folder, data):
    import mlx.core as mx
    from ..bird_encoder import encode, quantize as tap

    # A training-only equivalence fixture for the remote PyTorch implementation.
    with np.load(data, allow_pickle=False) as f:
        n = int(f["lengths"][0])
        q, s = f["front"][:n], f["scale"][:n]
    x = (q.reshape(*s.shape, 32).astype("f") * s[..., None]).reshape(n, 4, 320).astype(np.float16)
    from ..bird_encoder import AHEAD, block
    z = mx.array(x[None])
    selected = []
    for j, layer in enumerate(net[1]):
        z, _ = block(layer, z, AHEAD[j], mx.arange(n), stride=1)
        if j == 2:
            selected.extend((z[:, :, -5], z[:, :, -2]))
        if j == 5:
            selected.extend(z[:, :, -k] for k in (9, 6, 3, 1))
    target = np.asarray(tap(mx.stack(selected, axis=2)))[0]
    return cache(folder / "reference.npz", lambda: dict(reference=target))


def main(limit, rest):
    import mlx.core as mx
    from ..bird_encoder import frontend

    start = time.monotonic()
    idx, rows, lens, order = source("train")
    base = C20 / "train"
    folder = ROOT / "train-front"
    stamp(folder, dict(program=digest(Path(__file__)), index=digest(base / "index.json"),
                       weights=digest(SPEECH)))
    net = weights()
    mx.set_cache_limit(160 * 2**20)
    marks = phones("train", rows)
    parts = []
    count = 0
    event_count = 0
    for i, part in enumerate(idx["parts"]):
        path = base / part["file"]
        ids = order[count:count+part["clips"]]
        sizes = lens[ids] * 4
        def produce():
            assert path.name == f"prefix-{i:03d}.npz" and digest(path) == part["sha256"]
            with np.load(path, allow_pickle=False) as f:
                assert np.array_equal(f["lengths"]*4, sizes)
                events, kind = f["events"], f["kind"]
            expected = []
            for j, k in enumerate(ids):
                row = rows[k]
                assert ("ordinary", "confusable", "target")[kind[j]] == row["kind"]
                for c, (a, b), p in zip(row["labels"], row["times"], marks.get(row["id"], []), strict=True):
                    expected.append((j, c, a, b, p or a))
            assert np.array_equal(events, np.asarray(expected, np.int32).reshape(-1, 5))
            out = np.empty((part["frames"], 4, 320), np.int8)
            scale = np.empty((len(out), 4, 10), np.float16)
            at = 0
            for sl, valid in groups(sizes, limit):
                x = audio_batch([rows[k] for k in ids[sl]], sizes[sl])
                h, _ = frontend(net[0], mx.array(x))
                raw = np.asarray(h)[valid]
                q, s = quantize(raw)
                out[at:at+len(q)] = q
                scale[at:at+len(q)] = s
                at += len(q)
                if rest:
                    time.sleep(rest)
            assert at == int(sizes.sum()) == len(out)
            return dict(front=out, scale=scale, events=events, kind=kind, lengths=sizes)

        dest = folder / f"front-{i:03d}.npz"
        parts.append(cache(dest, produce))
        if not i:
            ref = reference(net, folder, dest)
        count += len(ids)
        event_count += part["events"]
        publish(front=count, ntrain=len(rows))
        print(i + 1, "/", len(idx["parts"]), count, "training clips, sec", round(time.monotonic()-start, 1))
    assert count == 30768 and event_count == 8268
    write(folder / "index.json", dict(parts=parts, reference=ref, frames=idx["frames"], count=count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--rest", type=float, default=0.075)
    main(**vars(parser.parse_args()))
