"""Build the minimum time-aligned teacher payload. Omit all private intermediate states."""

import numpy as np

from .common import (
    CAD,
    INDEX,
    PREV,
    ROOT,
    SOURCE,
    SPLIT_SHA,
    TEACHERS,
    publish,
    read,
    sha,
    write,
)


def main():
    assert sha(CAD / "train/index.json") == SOURCE
    assert sha(PREV / "training.json") == TEACHERS
    idx = read(CAD / "train/index.json")
    kd = read(PREV / "training.json")
    assert idx["manifest"] == kd["manifest"] == SPLIT_SHA
    assert idx["input"]["split"] == kd["split"] == "train"
    assert all(
        read(PREV / f"train-{name}/source.json")["index"] == SOURCE
        for name in ("original", "rapid")
    )
    dest = ROOT / "targets"
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    publish(prepare=1)
    for i, (src, part) in enumerate(zip(idx["parts"], kd["parts"], strict=True)):
        assert src["file"] == f"prefix-{i:03d}.npz" and src["input"] == idx["input"]
        with np.load(CAD / "train" / src["file"], allow_pickle=False) as f:
            lengths = f["lengths"] * 4
        n = int(sum(lengths.tolist()))
        assert n == src["frames"] and len(lengths) == src["clips"]
        data = {"lengths": lengths}
        for key, shape in (("original", (n // 4, 3, 5)), ("rapid", (n, 15, 5))):
            rec = part[key]
            assert rec["file"] == f"{key}-{i:03d}.npz"
            path = PREV / f"train-{key}" / rec["file"]
            assert not path.is_symlink() and sha(path) == rec["sha256"]
            with np.load(path, allow_pickle=False) as f:
                assert np.array_equal(lengths, f["lengths"])
                x = f[key]
            assert x.shape == shape and x.dtype == np.float16 and np.isfinite(x).all()
            data[key] = x
        p = dest / f"scores-{i:03d}.npz"
        with p.with_suffix(".new").open("wb") as fp:
            np.savez(fp, **data)
        p.with_suffix(".new").replace(p)
        out.append({"file": p.name, "sha256": sha(p), "size": p.stat().st_size})
        if (i + 1) % 10 == 0 or i == 120:
            print("Train-only shards", i + 1, flush=True)
            publish(prepared=i + 1)
    assert len(out) == 121
    write(
        INDEX, {"split": "train", "source": SOURCE, "teacher": TEACHERS, "parts": out}
    )
    print("Verified", sum(r["size"] for r in out), "bytes of teacher scores")
    publish(prepare=2)


if __name__ == "__main__":
    main()
