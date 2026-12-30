"""Precompute bounded acoustic shards. No validation or test teacher outputs are distilled."""

import argparse
import json
import time

import numpy as np

from .acoustic import extract, BINS
from .corpus import ROOT, audio, digest, write
from .progress import report
from .states import Features, index_batch

VERSION = "log80x8-center-v1"


def mel_dir(split):
    return ROOT / ("acoustic-" + split)


def transform(rows, lengths):
    return np.concatenate([extract(audio(r), int(n)) for r, n in zip(rows, lengths, strict=True)])


def prepare(split, quiet):
    start = time.monotonic()
    data = Features(split, verify=False)
    dest = mel_dir(split)
    dest.mkdir(exist_ok=True, parents=True)
    meta = dest / "summary.json"
    info = dict(
        version=VERSION,
        manifest=digest(ROOT / (split + ".jsonl")),
        order=digest(data.src / "summary.json"),
        frames=sum(data.frames),
        bins=BINS,
    )
    if meta.exists():
        rec = json.loads(meta.read_text())
        if not all(rec.get(k) == v for k, v in info.items()):
            raise ValueError("Acoustic settings changed")
        if all(digest(dest / f"mel-{j:04}.npy") == v for j, v in enumerate(rec["shards"])):
            print("Reusing", split, len(data.rows), "recordings")
            return
        raise ValueError("Acoustic shard changed")
    sx = np.zeros(BINS, np.float64)
    sq = sx.copy()
    total = len(data.rows)
    fingerprints = []
    for j, (_, lengths, offset) in enumerate(data.shards):
        out = dest / f"mel-{j:04}.npy"
        x = transform(data.rows[offset : offset + len(lengths)], lengths)
        if x.shape != (int(lengths.sum()), 8, BINS) or x.dtype != np.uint8:
            raise ValueError("Acoustic length changed")
        tmp = out.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f, x, allow_pickle=False)
        tmp.replace(out)
        fingerprints.append(digest(out))
        if split == "train":
            s = x.reshape(-1, BINS).astype(np.float32)
            sx += np.sum(s, axis=0, dtype=np.float64)
            sq += np.sum(s * s, axis=0, dtype=np.float64)
        done = offset + len(lengths)
        elapsed = time.monotonic() - start
        if not quiet:
            report(
                phase=8,
                chunk=80,
                batch=j + 1,
                batches=len(data.shards),
                done=done,
                total=total,
                elapsed=elapsed,
                eta=elapsed * (total - done) / done,
            )
        if (j + 1) % 15 == 0 or done == total:
            print(split, done, "/", total, "sec", round(elapsed, 1), flush=True)
    if split == "train":
        mean = sx / (8 * sum(data.frames))
        std = np.sqrt(sq / (8 * sum(data.frames)) - mean**2)
        info.update(mean=mean.tolist(), std=std.tolist())
    write(meta, dict(**info, shards=fingerprints, seconds=time.monotonic() - start))


class Acoustic(Features):
    def __init__(self, split, verify=True):
        super().__init__(split, verify=False)
        self.mel = mel_dir(split)
        self.info = json.loads((self.mel / "summary.json").read_text())
        if (
            self.info["order"] != digest(self.src / "summary.json")
            or self.info["version"] != VERSION
            or self.info["manifest"] != digest(ROOT / (split + ".jsonl"))
            or len(self.shards) != len(self.info["shards"])
        ):
            raise ValueError("Acoustic order changed")
        if verify and any(
            digest(self.mel / f"mel-{j:04}.npy") != v for j, v in enumerate(self.info["shards"])
        ):
            raise ValueError("Corrupt acoustic inputs")

    def ranges(self, j, frame_cap=5000):
        _, lengths, offset = self.shards[j]
        n = max(1, frame_cap // int(max(lengths)))
        for start in range(0, len(lengths), n):
            index, valid = index_batch(lengths[start : start + n])
            if start:
                index += int(lengths[:start].sum())
            yield index, valid, start + offset

    def sizes(self, frame_cap):
        return sum(1 for j in range(len(self.shards)) for _ in self.ranges(j, frame_cap))

    def groups(self, shuffle=None, distill=None, frame_cap=5000):
        order = np.arange(len(self.shards))
        if shuffle is not None:
            shuffle.shuffle(order)
        for j in order:
            x = np.load(self.mel / f"mel-{j:04}.npy", allow_pickle=False)
            if len(x) != int(self.shards[j][1].sum()):
                raise ValueError("Mismatched length")
            teach = distill(j) if distill else None
            splits = list(self.ranges(j, frame_cap))
            if shuffle is not None:
                shuffle.shuffle(splits)
            for index, valid, offset in splits:
                y = (
                    np.where(valid[:, :, None], self.labels[j][index], -100)
                    if self.labels
                    else None
                )
                extra = tuple(t[index] for t in teach) if teach else None
                yield x[index], y, valid, offset, extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("train", "dev", "test"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    for name in args.splits:
        prepare(name, args.quiet)


if __name__ == "__main__":
    main()
