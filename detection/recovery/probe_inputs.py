"""Training-only Nemotron representations for the separate layer comparison."""

import argparse
import subprocess
import time

import numpy as np

from ..bird_io import digest, read
from ..earlybird_corpus import write
from ..states import Features
from .common import OUT, publish

ROOT = OUT / "probe"
NORM = ROOT / "normalization.npz"


def materialize(split):
    """Use the frozen encoder's cached outputs. Normalize per channel on training only."""
    if split == "train":
        from ..bird_features import Features as Bird
        from .pack import validate

        main = Bird("train", verify=False)
        validate(main.rows)
        rows = main.rows
        sizes = main.lens
        off = main.offsets
    else:
        from .observations import clocks, inputs

        if split == "test":
            from .probe_eval import locked

            locked()
        rows = inputs(split)
        sizes, off = clocks(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    source = Features(split)
    summary = read(source.src / "summary.json")
    assert summary["chunk_frames"] == 1 and summary["algorithm"] == "causal-v1"
    train = read(source.src.parent / "nemotron-80-train/summary.json")
    assert train["model_sha256"] == summary["model_sha256"]
    if split == "train":
        center, scale = source.moments()
        if not NORM.exists():
            np.savez(NORM, center=center, scale=scale)
        with np.load(NORM, allow_pickle=False) as p:
            np.testing.assert_array_equal(center, p["center"])
            np.testing.assert_array_equal(scale, p["scale"])
    with np.load(NORM, allow_pickle=False) as p:
        center, scale = p["center"], p["scale"]
    path = ROOT / (split + ".npy")
    receipt = path.with_suffix(".json")
    src = {
        "norm": digest(NORM),
        "encoder": digest(source.src / "summary.json"),
        "index": digest(OUT / "train/index.json")
        if split == "train"
        else digest(OUT / split / "receipt.json"),
    }
    if receipt.exists():
        info = read(receipt)
        assert info["sha"] == digest(path) and info["source"] == src
    else:
        total = int(sizes.sum())
        result = np.lib.format.open_memmap(path, mode="w+", dtype="i1", shape=(total, 2048))
        lookup = {r["id"]: i for i, r in enumerate(rows)}
        for j, (_, lengths, start) in enumerate(source.shards):
            q, s = source.read(j)
            value = (q.astype("f") * s.astype("f")).reshape(-1, 2048)
            assert np.isfinite(value).all()
            block = np.rint(((value - center) * scale).clip(-6, 6) * 20).astype("i1")
            pos = 0
            for k, length in enumerate(lengths):
                r = source.rows[start + k]
                idx = lookup.pop(r["id"])
                assert (
                    r["sha256"] == rows[idx]["sha256"]
                    and sizes[idx] == length
                    and r["split"] == split
                )
                result[off[idx] : off[idx] + length] = block[pos : pos + length]
                pos += length
            assert pos == len(block)
            if (j + 1) % 500 == 0:
                print(split, j + 1, len(source.shards), flush=True)
        assert not lookup
        result.flush()
        write(receipt, {"source": src, "sha": digest(path), "ticks": total, "clips": len(rows)})
    return np.load(path, mmap_mode="r", allow_pickle=False)


def training():
    from ..bird_features import Features as Bird

    start = time.monotonic()
    value = materialize("train")
    base = read(OUT / "train/index.json")
    data = Bird("train", verify=False)
    assert len(value) == base["ticks"] and len(data.items) == 500
    parts = []
    folder = ROOT / "train"
    folder.mkdir(exist_ok=True)
    pos = 0
    for j, part in enumerate(base["parts"]):
        batch = data.items[j * 4 : j * 4 + 4]
        n = sum(int(lens.sum()) for _, lens, _ in batch)
        assert sum(len(lens) for _, lens, _ in batch) == part["clips"]
        dest = folder / f"layers-{j:03d}.zst"
        tmp = dest.with_suffix(".pending")
        with tmp.open("wb") as fp:
            subprocess.run(
                ["zstd", "-q", "--single-thread", "-2", "-c"],
                input=memoryview(value[pos : pos + n]),
                stdout=fp,
                check=True,
            )
        tmp.replace(dest)
        parts.append(
            {"file": dest.name, "ticks": n, "sha256": digest(dest), "size": dest.stat().st_size}
        )
        pos += n
        if j % 10 == 0 or j + 1 == len(base["parts"]):
            print(
                "training-only layers",
                j + 1,
                len(parts),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            publish(probe_parts=j + 1)
    assert pos == len(value)
    summary = {
        "base": digest(OUT / "train/index.json"),
        "source": base["source"],
        "license": base["license"],
        "encoder": "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
        "norm": digest(NORM),
        "transform": "Layer 16 and 24 training activations, standardized and quantized, one 80 ms clock.",
        "parts": parts,
    }
    write(folder / "index.json", summary)
    print(
        "Training features ready",
        digest(folder / "index.json"),
        sum(p["size"] for p in parts),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "dev", "test"])
    args = p.parse_args()
    if args.split == "train":
        training()
    else:
        print(materialize(args.split).shape)
