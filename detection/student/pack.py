"""Check every numeric field against source clips. Build a training-only file list."""

import argparse

import numpy as np

from ..cadence.paths import TRAIN_SHA
from .shared import C20, ROOT, SPEECH, Path, digest, publish, read, source, write

NAMES = ("front", "original", "rapid")
INDEX = ROOT / "training.json"
C20_INDEX = "8f0df50dcfbcded44f7639223683396ccee6187dcd277df6e01f4c753c465752"
ENCODER = "ca977dac61237e26dde10096cf60edd42e3a6d7c68045eb77ba7df9d19a14129"


def verify_fields(key, archive, sizes, events):
    n = int(sizes.sum())
    fields = {
        "front": {"front": ((n,4,320), "int8"), "scale": ((n,4,10), "float16"),
                  "events": ((events,5), "int32"), "kind": ((len(sizes),), "uint8")},
        "original": {"original": ((n//4,3,5), "float16"), "original_hint": ((n//4,288), "int8")},
        "rapid": {"rapid": ((n,15,5), "float16"), "rapid_hint": ((n,128), "int8")},
    }[key]
    assert set(archive.files) == set(fields) | {"lengths"}
    assert np.array_equal(archive["lengths"], sizes) and archive["lengths"].dtype == np.int32
    for name, (shape, dtype) in fields.items():
        x = archive[name]
        assert x.dtype == np.dtype(dtype) and x.shape == shape
        if x.dtype.kind == "f":
            assert np.isfinite(x).all()


def bundle(limit=None):
    assert digest(C20 / "train/index.json") == C20_INDEX
    assert digest(SPEECH) == ENCODER
    idx, rows, lens, order = source("train")
    assert idx["manifest"] == TRAIN_SHA
    dirs = {key: ROOT / ("train-" + key) for key in NAMES}
    for key, folder in dirs.items():
        doc = read(folder / "source.json")
        assert doc["index"] == C20_INDEX and doc["program"] == digest(Path(__file__).with_name(key+".py"))
    assert read(dirs["front"] / "source.json")["weights"] == ENCODER
    assert read(dirs["original"] / "source.json")["teacher"]["manifest"] == TRAIN_SHA
    ref = read(dirs["front"] / "reference.json")
    assert ref["file"] == "reference.npz" and digest(dirs["front"]/ref["file"]) == ref["sha256"]
    with np.load(dirs["front"] / ref["file"], allow_pickle=False) as f:
        assert f.files == ["reference"] and f["reference"].shape == (96,6,320) and f["reference"].dtype == np.int8
    parts = []
    count = total = 0
    for i, part in enumerate(idx["parts"][:limit]):
        sizes = lens[order[count:count+part["clips"]]] * 4
        assert int(sizes.sum()) == part["frames"]
        records = {}
        for key, folder in dirs.items():
            file = folder / f"{key}-{i:03d}.npz"
            record = read(file.with_suffix(".json"))
            assert not file.is_symlink() and file.stat().st_size == record["size"]
            assert record == dict(file=file.name, size=record["size"], sha256=digest(file))
            with np.load(file, allow_pickle=False) as f:
                verify_fields(key, f, sizes, part["events"])
                if key == "front":
                    with np.load(C20 / "train" / part["file"], allow_pickle=False) as old:
                        for column in ("events", "kind"):
                            assert np.array_equal(f[column], old[column])
            total += record["size"]
            records[key] = record
        count += len(sizes)
        parts.append(records)
        if i % 10 == 0 or i == 120:
            print(len(parts), "parts verified", count, "clips")
    if limit is not None:
        return
    assert count == len(rows) == 30768 and len(parts) == 121
    for key in NAMES:
        assert [p[key] for p in parts] == read(dirs[key] / "index.json")["parts"]
    result = dict(split="train", manifest=TRAIN_SHA, base=ENCODER, reference=ref, parts=parts)
    if INDEX.exists():
        assert read(INDEX) == result
    else:
        write(INDEX, result)
    size = total + SPEECH.stat().st_size + ref["size"] + INDEX.stat().st_size
    print("Verified training-only files", size, "bytes", digest(INDEX))
    publish(ready=1, bytes=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    bundle(**vars(parser.parse_args()))
