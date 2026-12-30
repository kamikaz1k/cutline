"""Fixed-memory replay. Carry 64 past inputs into each layer and emit only new scores."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.stt.models.nemotron_asr.conformer import create_chunked_limited_mask

from ..cadence.front import dequantize, front, quantize
from ..cadence.predict import margins
from ..earlybird_corpus import pcm
from ..nemotron import mel
from ..student.playlists import FRESH
from ..tokens import steps
from . import LAYOUT
from .common import ROOT, read, sha, write
from .package import load_file
from .predict import hidden

STEP = 384
PAST = 64  # 56 attention positions plus eight preceding convolution inputs.
KEEP = 48  # 36 classifier history ticks, rounded up to a whole phase group.
SHORT = ("held", "other", "mfa", "ordinary", "confusable")
SETS = (*SHORT, "long")
INPUTS = ROOT / "validation" / "inputs"


def vectorize(net, waves, length):
    melbank = mx.concatenate([mel(net, x, length) for x in waves])
    values = np.asarray(front(net, melbank, length))
    return quantize(values)


class Bounded:
    def __init__(self, net, params):
        self.net = net
        self.head = params
        self.history = [None] * len(net.encoder.layers)
        self.f = self.s = None

    def push(self, x):
        assert x.ndim == 2 and x.shape[0] % 4 == 0 and x.shape[1] == 1024
        enc = self.net.encoder
        split, taps = LAYOUT[len(enc.layers)]
        count = x.shape[0] // 4
        h = x.reshape(count, 4, 1024).transpose(1, 0, 2)
        width = count + (0 if self.history[0] is None else self.history[0].shape[1])
        mask = create_chunked_limited_mask(width, 56, 0).astype(h.dtype)
        pos = enc.pos_enc.pos_emb_for(width, h.dtype)
        pos = mx.broadcast_to(pos, (4, *pos.shape[1:]))
        slow = []
        for i, layer in enumerate(enc.layers):
            old = self.history[i]
            full = h if old is None else mx.concatenate([old, h], axis=1)
            assert full.shape[1] == width
            self.history[i] = mx.contiguous(full[:, -PAST:])
            h = layer(full, pos[: full.shape[0]], mask)[:, -count:]
            if i + 1 == split:
                fast = h.transpose(1, 0, 2).reshape(1, count * 4, 1024)
                h = h[:1]
            if i + 1 in taps:
                slow.append(h)
        slow = mx.concatenate(slow, axis=-1)
        if self.f is not None:
            fast = mx.concatenate([self.f, fast], 1)
            slow = mx.concatenate([self.s, slow], 1)
        self.f = mx.contiguous(fast[:, -KEEP:])
        self.s = mx.contiguous(slow[:, -KEEP // 4 :])
        scores = margins(self.head, fast, slow)[0, -count * 4 :]
        mx.eval(self.f, self.s, self.history, scores)
        return np.asarray(scores)


def full_input(net, audio, block=STEP):
    size = steps(len(audio))
    # Four full 80 ms blocks cover the mel pre-emphasis and all front-end filters.
    for begin in range(0, size, block):
        stop = min(size, begin + block)
        before = min(4, begin)
        w = audio[(begin - before) * 1280 : stop * 1280]
        q, s = vectorize(net, [w], stop - begin + before)
        yield q[0, 4 * before :], s[0, 4 * before :]


def same_history(net, params):
    # Compare a monolithic reference against many block sizes and two future inputs.
    audio = (
        np.random.default_rng(1991).normal(0, 0.08, size=1280 * 383 - 11).astype("f")
    )
    n = steps(len(audio))
    q, s = vectorize(net, [audio], n)
    x = dequantize(q, s)[0]
    expected = np.asarray(margins(params, *hidden(net, mx.array(x[None]))))[0]
    results = []
    for width in (31, 83, 192):
        chunks = [dequantize(q, s) for q, s in full_input(net, audio, width)]
        v = np.concatenate(chunks)
        err = float(np.linalg.norm((x - v).astype("f")) / np.linalg.norm(x.astype("f")))
        stream = Bounded(net, params)
        out = np.concatenate([stream.push(mx.array(c)) for c in chunks])
        same = Bounded(net, params)
        exact = np.concatenate(
            [
                same.push(mx.array(x[j : j + width * 4]))
                for j in range(0, len(x), width * 4)
            ]
        )
        rel = float(np.linalg.norm(expected - exact) / np.linalg.norm(expected))
        combined = float(np.linalg.norm(expected - out) / np.linalg.norm(expected))
        assert err < 0.02 and rel < 0.015 and combined < 0.03, (
            width,
            err,
            rel,
            combined,
        )
        results.append(
            {
                "width": width,
                "input": err,
                "encoder": rel,
                "overall": combined,
                "maxScore": float(abs(expected - exact).max()),
            }
        )
    changed = audio.copy()
    changed[320 * 733 :] = 0.0
    stream = Bounded(net, params)
    other = np.concatenate(
        [
            stream.push(mx.array(dequantize(q, s)))
            for q, s in full_input(net, changed, 192)
        ]
    )
    np.testing.assert_array_equal(other[:733], out[:733])
    assert not np.array_equal(other[733:], out[733:])
    return results


def manifest(tag):
    assert tag in SETS
    rows = read(FRESH / (tag + ".json"))
    assert all(set(r) == {"id", "path", "samples", "shift", "sha256"} for r in rows)
    assert len({(r["id"], r["shift"]) for r in rows}) == len(rows)
    return rows


def shards(tag, records):
    # Bound loaded speech memory. Longer uninterrupted files form separate shards.
    lengths = np.array([steps(r["samples"] + 16 * r["shift"]) for r in records])
    ids = np.argsort(lengths, kind="stable")
    for begin in range(0, len(ids), 1 if tag == "long" else 128):
        block = ids[begin : begin + (1 if tag == "long" else 128)]
        yield block, lengths[block]


def cache(net, tag, rest):
    records = manifest(tag)
    folder = INPUTS / tag
    folder.mkdir(parents=True, exist_ok=True)
    stamp = {
        "playlist": sha(FRESH / (tag + ".json")),
        "blocks": sha(Path(__file__)),
        "front": sha(Path("detection/cadence/front.py")),
        "source": sha(Path("detection/nemotron.py")),
    }
    parts = []
    begin = time.monotonic()
    for i, (ids, lens) in enumerate(shards(tag, records)):
        file = folder / f"{i:03d}.npz"
        marker = file.with_suffix(".json")
        if not marker.exists():
            vs = []
            for idx in ids:
                record = records[idx]
                w = pcm(record)
                if record["shift"]:
                    w = np.pad(w, (16 * record["shift"], 0))
                vs.append(w)
            chunks = []
            if tag == "long":
                for q, s in full_input(net, vs[0]):
                    chunks.append((q, s))
                    if rest:
                        time.sleep(rest / 2)
            else:
                cap = max(1, 1024 // int(max(lens)))
                for a in range(0, len(ids), cap):
                    sizes = lens[a : a + cap]
                    q, s = vectorize(net, vs[a : a + cap], int(max(sizes)))
                    keep = np.arange(q.shape[1])[None, :] < 4 * sizes[:, None]
                    chunks.append((q[keep], s[keep]))
                    if rest:
                        time.sleep(rest)
            arrays = {
                k: np.concatenate(items)
                for k, items in zip(("q", "s"), zip(*chunks, strict=True), strict=True)
            }
            assert (
                len(arrays["q"]) == 4 * int(lens.sum())
                and np.isfinite(arrays["s"]).all()
            )
            temp = file.with_suffix(".part")
            with temp.open("wb") as out:
                np.savez(out, ids=ids, lengths=lens, **arrays)
            temp.replace(file)
            write(marker, {"stamp": stamp, "file": file.name, "sha256": sha(file)})
            del chunks, arrays, vs
        rec = read(marker)
        assert rec["stamp"] == stamp and rec["sha256"] == sha(file)
        parts.append(rec)
        print(tag, i + 1, len(ids), round(time.monotonic() - begin, 1), "s", flush=True)
    write(
        folder / "index.json", {"stamp": stamp, "parts": parts, "count": len(records)}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--rest", type=float, default=0.024)
    args = parser.parse_args()
    model = ROOT / "preflight/mechanics-half.safetensors"
    net, params = load_file(model)
    qa = same_history(net, params)
    print(qa, flush=True)
    for key in args.sets:
        if key != "smoke":
            cache(net, key, args.rest)
