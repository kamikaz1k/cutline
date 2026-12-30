"""Mac inference for the compact models with one decision per new 20 ms of speech."""

import argparse
import time
from pathlib import Path

import numpy as np

from .front import audio_batch, groups, weights
from .shared import ROOT, SPEECH, digest, publish, read, source, write

ARMS = ("labels", "original", "rapid", "both", "features")
TAGS = tuple(f"{k}-{n}" for n in (4, 6) for k in ARMS)
LOCK = ROOT / "selection.json"


def run_path():
    receipt = read(ROOT / "run.json")
    folder = ROOT / receipt["folder"]
    assert folder.name.startswith("run-") and folder.parent == ROOT
    assert digest(folder / "run.json") == receipt["receipt"]
    assert digest(folder / "local.json") == receipt["hashes"]
    meta = read(folder / "run.json")
    assert meta["worker"] == read(folder / "worker.json")
    assert meta["worker"]["spec"]["base"] == digest(SPEECH)
    assert len(meta["worker"]["epochs"]) == 6*len(ARMS)
    return folder


def files(tag):
    assert tag in TAGS
    root = run_path()
    hashes = read(root / "worker.json")["weights"]
    h = root / f"{tag}-head.npz"
    assert digest(h) == hashes[h.name]
    if tag.endswith("-4"):
        return SPEECH, h
    p = root / f"{tag}-speech.npz"
    assert digest(p) == hashes[p.name]
    return p, h


def load_encoder(tag):
    import mlx.core as mx

    base, _ = files(tag)
    front, layers = weights()
    if base != SPEECH:
        with np.load(base, allow_pickle=False) as z:
            assert len(z.files) == 48
            layers = [{k[2:]:mx.array(z[k]) for k in z if k.startswith(f"{i}.")}
                      for i in range(6)]
    mx.eval(front, layers)
    return front, layers


def logits(head, x):
    from ..bird_batch import logits as forward, margins

    # The previous helper names its unit-stride dilation schedule "80".
    # Here that unit is one 20 ms tick, so actual delays are 1,2,4,8,16 ticks.
    return margins(forward(head, x, hop=80))


def path(split, tag):
    assert split in ("dev","test") and tag in TAGS
    return ROOT / split / (tag + ".npy")


def candidates(split):
    if split == "dev":
        return TAGS
    assert split == "test"
    from .evaluate import locked
    return tuple(sorted({cfg["name"] for cfg in locked()["settings"]}))


def scores(split, tag):
    assert tag in candidates(split)
    p = path(split, tag)
    meta = read(p.with_suffix(".json"))
    assert meta["sha256"] == digest(p)
    assert meta["weights"] == [digest(k) for k in files(tag)]
    assert meta["script"] == digest(Path(__file__))
    return np.load(p, allow_pickle=False, mmap_mode="r")


def predict_group(split, tags, limit, rest, offset, total):
    import mlx.core as mx
    from ..bird_batch import normalized
    from ..bird_encoder import encode
    from ..bird_live import load_head

    idx, rows, lens, order = source(split)
    sizes = lens*4
    off = sizes.cumsum()-sizes
    heads = {k: load_head(files(k)[1]) for k in tags}
    assert len({files(k)[0] for k in tags})==1
    encoder = load_encoder(tags[0])
    mx.set_cache_limit(256*2**20)
    pending = {}
    for tag in heads:
        p = path(split, tag)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.with_suffix(".json").exists():
            assert scores(split,tag).shape == (idx["frames"],15,5)
            continue
        pending[tag] = np.lib.format.open_memmap(p.with_suffix(".work"), mode="w+",
                                                 dtype=np.float32, shape=(idx["frames"],15,5))
    if not pending:
        return
    started = time.monotonic()
    seen = np.zeros(len(rows), dtype=bool)
    for j in range(0,len(rows),256):
        part=order[j:j+256]
        for sl, _ in groups(sizes[part],limit):
            ids=part[sl]
            raw=audio_batch([rows[i] for i in ids],sizes[ids])
            taps=normalized(encode(encoder,mx.array(raw))[0])
            result=[logits(heads[tag],taps) for tag in pending]
            mx.eval(result)
            for tag, values in zip(pending,result,strict=True):
                arr=np.asarray(values)
                assert arr.shape==(len(ids),raw.shape[1],15,5) and np.isfinite(arr).all()
                for k,i in enumerate(ids):
                    pending[tag][off[i]:off[i]+sizes[i]]=arr[k,:sizes[i]]
            assert not seen[ids].any()
            seen[ids]=True
            if rest:
                time.sleep(rest)
        print(split,tags,int(seen.sum()),len(rows),round(time.monotonic()-started,1))
        if split=="dev":
            publish(assessing=1,scored=offset+int(seen.sum()),to_score=total)
    assert seen.all()
    for tag, values in pending.items():
        values.flush()
        p=path(split,tag)
        p.with_suffix(".work").replace(p)
        write(p.with_suffix(".json"),dict(split=split,tag=tag,sha256=digest(p),
              weights=[digest(k) for k in files(tag)],script=digest(Path(__file__))))


def predict(split,limit,rest):
    wanted=candidates(split)
    frozen=[tag for tag in wanted if tag.endswith("-4")]
    sets=([frozen] if frozen else []) + [[tag] for tag in wanted if tag.endswith("-6")]
    n={"dev":9196,"test":10610}[split]
    for i,tags in enumerate(sets):
        predict_group(split,tags,limit,rest,i*n,len(sets)*n)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["dev","test"])
    p.add_argument("--limit",type=int,default=1536)
    p.add_argument("--rest",type=float,default=0.045)
    predict(**vars(p.parse_args()))
