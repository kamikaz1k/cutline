"""Local-only, bounded MLX inference. Score files are stored in stable input order."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..cadence.front import dequantize
from ..cadence.online import LiveHead
from ..cadence.predict import margins
from ..nemotune.predict import batches
from ..nemotune.prepare import inputs
from ..tokens import steps
from . import LAYOUT
from .common import BASE, CAD, ROOT, publish, read, sha, write
from .package import TAGS, depth, half_head, half_path, load_file, package, path


def hidden(net, x):
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_asr.conformer import create_chunked_limited_mask

    b, n, d = x.shape
    assert n % 4 == 0 and d == 1024
    t = n // 4
    enc = net.encoder
    split, taps = LAYOUT[len(enc.layers)]
    h = x.reshape(b, t, 4, d).transpose(0, 2, 1, 3).reshape(b * 4, t, d)
    h, pos = enc.pos_enc(h)
    mask = create_chunked_limited_mask(t, 56, 0).astype(h.dtype)
    pos = mx.broadcast_to(pos, (4 * b, *pos.shape[1:]))
    for layer in enc.layers[:split]:
        h = layer(h, pos, mask)
    phases = h.reshape(b, 4, t, d)
    fast = phases.transpose(0, 2, 1, 3).reshape(b, n, d)
    slow = phases[:, 0]
    out = []
    for j, layer in enumerate(enc.layers[split:], split + 1):
        slow = layer(slow, pos[:b], mask)
        if j in taps:
            out.append(slow)
    assert len(out) == 4
    return fast, mx.concatenate(out, axis=-1)


def parity(net, params):
    import mlx.core as mx

    with np.load(CAD / "train/prefix-000.npz", allow_pickle=False) as f:
        x = dequantize(f["q"][:272], f["s"][:272])
    cuts = (1, 2, 3, 4, 21, 94, 231, 264)
    z = np.repeat(x[None], len(cuts) + 1, axis=0)
    for j, k in enumerate(cuts, 1):
        z[j, k:] = 0.0
    f, s = hidden(net, mx.array(z))
    scores = np.asarray(margins(params, f, s))
    assert np.isfinite(scores).all()
    for j, k in enumerate(cuts, 1):
        np.testing.assert_array_equal(scores[j, :k], scores[0, :k])
        assert not np.array_equal(scores[j, k:], scores[0, k:])
    fast, slow = np.asarray(f[0]).astype("f"), np.asarray(s[0]).astype("f")
    inc = LiveHead({k: np.asarray(v) for k, v in params.items()})
    single = np.stack(
        [inc.step(h, slow[j // 4] if j % 4 == 0 else None) for j, h in enumerate(fast)]
    )
    err = float(np.max(np.abs(single - scores[0])))
    assert err < 0.001, err
    return {"prefix": sum(cuts), "head": err}


def names(tag, bits):
    return [tag, tag + "-half"] if depth(tag) == 6 and bits == 4 else [tag]


def folder(split, name, bits=4):
    assert split in ("dev", "test")
    return ROOT / f"w{bits}" / split / name


def standalone(name, bits=4):
    file = path(name.removesuffix("-half"), bits)
    return half_path(file) if name.endswith("-half") else file


def inputs_for(split):
    assert split in ("dev", "test")
    file = CAD / split / "index.json"
    idx = read(file)
    assert (
        idx["input"]["split"] == split and idx["events"] == 0 and idx["model"] == BASE
    )
    assert idx["input"]["prev"] == sha(
        CAD.parent / "nemotron-finetune" / split / "index.json"
    )
    for filename, key in [("front", "front"), ("prepare", "source")]:
        assert idx["input"][key] == sha(Path("detection/cadence") / (filename + ".py"))
    sizes = np.array([4 * steps(r["samples"]) for r in inputs(split)], np.int32)
    assert len(sizes) == idx["clips"] and sizes.sum() == idx["frames"]
    return idx, sizes, np.argsort(sizes, kind="stable")


def signature(name, split, bits):
    file = standalone(name, bits)
    meta = read(file.with_suffix(".json"))
    assert meta["name"] == name.removesuffix("-half") and meta["bits"] == bits
    assert bool(meta.get("half_head")) == name.endswith("-half")
    return {
        "model": meta["sha256"],
        "index": sha(CAD / split / "index.json"),
        "program": sha(Path(__file__)),
        "package": sha(Path(__file__).with_name("package.py")),
        "implementation": sha(Path("detection/cadence/predict.py")),
    }


def predict(split, tag, bits=4, limit=4096, rest=0.06):
    import mlx.core as mx

    if split == "test":
        from .evaluate import locked

        check = locked(bits)
        assert tag in check["tags"]
    dest = package(tag, bits)
    net, params = load_file(dest)
    heads = {tag: params}
    if len(names(tag, bits)) == 2:
        extra, half = load_file(half_head(dest))
        from mlx.utils import tree_flatten

        a, b = (
            dict(tree_flatten(net.parameters())),
            dict(tree_flatten(extra.parameters())),
        )
        assert set(a) == set(b) and all(mx.array_equal(a[k], b[k]).item() for k in a)
        del extra, a, b
        heads[tag + "-half"] = half
    idx, sizes, order = inputs_for(split)
    total = len(order)
    markers = {}
    active = {}
    for key, head in heads.items():
        output = folder(split, key, bits)
        output.mkdir(parents=True, exist_ok=True)
        pin = output / "source.json"
        sig = signature(key, split, bits)
        if pin.exists():
            assert read(pin) == sig
        else:
            write(pin, sig)
        complete = output / "complete.json"
        if complete.exists():
            assert read(complete)["source"] == sig
            continue
        markers[key] = {"source": sig, "parity": parity(net, head), "files": {}}
        print("Causal checks", key, markers[key]["parity"], flush=True)
        active[key] = head
    if not active:
        return
    start = time.monotonic()
    done = 0
    for i, part in enumerate(idx["parts"]):
        p = CAD / split / part["file"]
        ids = order[i * 256 : (i + 1) * 256]
        assert p.name == f"prefix-{i:03d}.npz" and sha(p) == part["sha256"]
        outputs = {k: folder(split, k, bits) / f"scores-{i:03d}.npy" for k in active}
        needed = {
            k: []
            for k, file in outputs.items()
            if not file.with_suffix(".json").exists()
        }
        if needed:
            with np.load(p, allow_pickle=False) as f:
                assert set(f.files) == {"q", "s", "lengths"} and np.array_equal(
                    4 * f["lengths"], sizes[ids]
                )
                vectors = dequantize(f["q"], f["s"])
            for ptr, valid in batches(sizes[ids], limit):
                fast, slow = hidden(net, mx.array(vectors[ptr]))
                parts = {k: margins(active[k], fast, slow) for k in needed}
                mx.eval(parts)
                for k, y in parts.items():
                    scores = np.asarray(y)[valid]
                    assert (
                        scores.shape == (int(valid.sum()), 15, 5)
                        and np.isfinite(scores).all()
                    )
                    needed[k].append(scores)
                if rest:
                    time.sleep(rest)
            for k, items in needed.items():
                file = outputs[k]
                assert sum(map(len, items)) == len(vectors)
                temp = file.with_suffix(".new")
                with temp.open("wb") as fp:
                    np.save(fp, np.concatenate(items), allow_pickle=False)
                temp.replace(file)
                write(file.with_suffix(".json"), {"hash": sha(file)})
        for k, file in outputs.items():
            h = read(file.with_suffix(".json"))["hash"]
            assert sha(file) == h
            markers[k]["files"][file.name] = h
        done += len(ids)
        if i % 3 == 0 or done == total:
            print(
                split,
                tag,
                done,
                total,
                round(time.monotonic() - start, 1),
                "s",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB",
                flush=True,
            )
        if bits == 4:
            publish(
                local_depth=depth(tag),
                local_epoch=int(tag[-2:]),
                local_clips=done,
                local_total=total,
                local_test=int(split == "test"),
            )
    assert done == total
    for k, meta in markers.items():
        write(
            folder(split, k, bits) / "complete.json",
            dict(meta, seconds=time.monotonic() - start, peak=mx.get_peak_memory()),
        )
    if bits == 4:
        publish(
            **{
                "dev_done" if split == "dev" else "tested": sum(
                    (folder(split, t, bits) / "complete.json").is_file() for t in TAGS
                )
            }
        )


def scores(split, name, bits=4):
    idx, sizes, order = inputs_for(split)
    root = folder(split, name, bits)
    rec = read(root / "complete.json")
    assert rec["source"] == signature(name, split, bits)
    out = np.empty((int(sizes.sum()), 15, 5), np.float32)
    seen = np.zeros(len(order), bool)
    off = sizes.cumsum() - sizes
    for j, part in enumerate(idx["parts"]):
        file = root / f"scores-{j:03d}.npy"
        assert rec["files"][file.name] == sha(file)
        y = np.load(file, allow_pickle=False)
        assert y.shape == (part["frames"], 15, 5) and y.dtype == np.float32
        start = 0
        for i in order[j * 256 : j * 256 + 256]:
            assert not seen[i]
            n = sizes[i]
            out[off[i] : off[i] + n] = y[start : start + n]
            seen[i] = True
            start += n
        assert start == len(y)
    assert seen.all()
    return out


def smoke():
    demo = ROOT / "preflight/mechanics.safetensors"
    for file in (demo, half_head(demo)):
        print(
            "Prefix and incremental classifier QA", file.name, parity(*load_file(file))
        )
    print("Development inputs", len(inputs_for("dev")[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test", "smoke"))
    p.add_argument("tags", nargs="*")
    p.add_argument("--bits", type=int, choices=(4, 16), default=4)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--rest", type=float, default=0.06)
    a = p.parse_args()
    if a.split == "smoke":
        smoke()
    else:
        for name in a.tags or TAGS:
            assert name in TAGS
            file = folder(a.split, name, a.bits) / "complete.json"
            if not file.exists() or not all(
                (folder(a.split, k, a.bits) / "complete.json").exists()
                for k in names(name, a.bits)
            ):
                predict(a.split, name, a.bits, a.limit, a.rest)
