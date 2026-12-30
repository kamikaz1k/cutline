"""Apply locked speech policies to secondary, label-free playlists on the Mac."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..bird_end import active_trace
from ..cadence.front import dequantize
from ..cadence.realtime import batch_events
from ..earlybird_corpus import pcm
from ..nemotune.predict import batches
from ..student.playlists import FRESH
from ..tokens import steps
from .common import ROOT, publish, read, sha, write
from .evaluate import locked, lockfile
from .package import TAGS, load_file
from .predict import hidden, margins, standalone

VALID = ROOT / "validation"
SETS = ("held", "other", "mfa", "ordinary", "confusable", "long")


def rule_key(cfg):
    return f"{cfg['ms']}-{cfg['tier']}"


def rules(doc, name):
    return {
        rule_key(c): c
        for c in doc["settings"]
        if c["name"] == name.removesuffix("-half")
    }


def encode(events, z):
    trace = active_trace(events, z, hop=20)
    return [
        {"label": c, "time": t, "active": [v for _, v, _ in trace[t]]}
        for c, t in events
    ]


def sparse(record, z, settings):
    ticks = 4 * steps(record["samples"] + 16 * record["shift"])
    assert z.shape == (ticks, 15, 5) and np.isfinite(z).all()
    return {
        "id": record["id"],
        "shift": record["shift"],
        "samples": record["samples"] + 16 * record["shift"],
        "packets": ticks,
        "events": {key: encode(batch_events(z, c), z) for key, c in settings.items()},
    }


def payload(item, cfg):
    key = str(cfg["ms"])
    return {
        **item,
        "events": {key: item["events"][rule_key(cfg)]},
        "extensions": {key: cfg["extension"]},
        "activeSeconds": 0.0,
    }


def path(name, tag, live=False):
    assert tag in SETS and name.removesuffix("-half") in TAGS
    return VALID / ("stream" if live else "alerts") / name / (tag + ".json")


def stamp(name, tag, live=False):
    source = standalone(name)
    files = [
        Path(__file__),
        lockfile(),
        FRESH / (tag + ".json"),
        Path("docs/DEPTH_VALIDATION.md"),
        Path("detection/cadence/realtime.py"),
        Path("detection/earlybird_corpus.py"),
    ]
    if live:
        files += [Path("detection/depth/stream.py"), Path("detection/fast.py")]
    else:
        files += [
            Path("detection/depth/blocks.py"),
            VALID / "inputs" / tag / "index.json",
        ]
    return {
        "model": read(source.with_suffix(".json"))["sha256"],
        "paths": {str(f): sha(f) for f in files},
    }


def read_verified(name, tag, live=False):
    file = path(name, tag, live)
    assert file.with_suffix(".sha256").read_text().strip() == sha(file)
    obj = read(file)
    assert obj["stamp"] == stamp(name, tag, live)
    return obj["rows"]


def save(name, tag, rows, live=False):
    file = path(name, tag, live)
    records = read(FRESH / (tag + ".json"))
    expected = [
        (r["id"], r["shift"], r["samples"] + 16 * r["shift"])
        for r in records
        if not live or r["shift"] == 0
    ]
    assert [(r["id"], r["shift"], r["samples"]) for r in rows] == expected
    write(file, {"stamp": stamp(name, tag, live), "rows": rows})
    file.with_suffix(".sha256").write_text(sha(file) + "\n")
    assert read_verified(name, tag, live) == rows


def source_chunks(net, params, tag, rest):
    import mlx.core as mx

    from .blocks import INPUTS, STEP, Bounded, manifest, shards

    data = manifest(tag)
    folder = INPUTS / tag
    index = read(folder / "index.json")
    assert index["stamp"]["playlist"] == sha(FRESH / (tag + ".json")) and index[
        "count"
    ] == len(data)
    assert index["stamp"]["blocks"] == sha(Path("detection/depth/blocks.py"))
    for num, ((ids, lens), part) in enumerate(
        zip(shards(tag, data), index["parts"], strict=True)
    ):
        file = folder / part["file"]
        assert (
            part["stamp"] == index["stamp"]
            and part["file"] == f"{num:03d}.npz"
            and sha(file) == part["sha256"]
        )
        with np.load(file, allow_pickle=False) as o:
            assert np.array_equal(ids, o["ids"]) and np.array_equal(lens, o["lengths"])
            vec = dequantize(o["q"], o["s"])
        assert vec.shape == (int(4 * lens.sum()), 1024)
        if tag == "long":
            assert len(ids) == 1
            state = Bounded(net, params)
            chunks = []
            for j in range(0, len(vec), 4 * STEP):
                chunks.append(state.push(mx.array(vec[j : j + 4 * STEP])))
                if rest:
                    time.sleep(rest / 2)
            yield int(ids[0]), np.concatenate(chunks)
            del state, chunks
        else:
            k = 0
            for ptr, valid in batches(4 * lens, 4096):
                z = np.asarray(margins(params, *hidden(net, mx.array(vec[ptr]))))
                for i, width in enumerate(valid.sum(axis=1)):
                    yield int(ids[k]), z[i, :width]
                    k += 1
                if rest:
                    time.sleep(rest)
            assert k == len(lens)
        del vec


def live_chunks(setup, records, rest):
    from .stream import capture

    for i, r in enumerate(records):
        if r["shift"]:
            continue
        x = pcm(r)
        waveform = np.pad(x, (0, steps(len(x)) * 1280 - len(x))).reshape(-1, 320)
        z, *_ = capture(setup, waveform, check=0, rest=rest / 4)
        yield i, z


def verify_front(net):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    # The inputs were prepared with the same, frozen, pretrained front end.
    front = "encoder.pre_encode."
    saved = mx.load(str(ROOT / "preflight/mechanics-half.safetensors"))
    actual = dict(tree_flatten(net.encoder.pre_encode.parameters()))
    assert len(actual) == sum(k.startswith(front) for k in saved) > 0
    for k, v in actual.items():
        assert mx.array_equal(v, saved[front + k]).item(), k


def validate(doc, name, sets, rest=0.06, live=False):
    import mlx.core as mx

    from .blocks import manifest, same_history
    from .stream import detector, warm

    cfgs = rules(doc, name)
    assert len(cfgs) == 9
    if live:
        cfgs = {k: v for k, v in cfgs.items() if v["tier"] == "primary"}
    file = standalone(name)
    start = time.monotonic()
    if live:
        setup = detector(file, cfgs)
        warm(setup)
    else:
        net, params = load_file(file)
        verify_front(net)
        qa = same_history(net, params)
        write(
            VALID / "verification" / (name + ".json"),
            {"model": sha(file), "history": qa},
        )
    for tag in sets:
        assert not live or tag in ("held", "other")
        if path(name, tag, live).with_suffix(".sha256").exists():
            read_verified(name, tag, live)
            continue
        rows = manifest(tag)
        payloads = [None] * len(rows)
        pairs = (
            live_chunks(setup, rows, rest)
            if live
            else source_chunks(net, params, tag, rest)
        )
        total = sum(not live or not r["shift"] for r in rows)
        for done, (idx, z) in enumerate(pairs, 1):
            assert payloads[idx] is None
            payloads[idx] = sparse(rows[idx], z, cfgs)
            if done % 256 == 0 or tag == "long" or done == total:
                print(
                    name,
                    tag,
                    "stream" if live else "batch",
                    done,
                    total,
                    round(time.monotonic() - start, 1),
                    "s",
                    round(mx.get_peak_memory() / 1e9, 2),
                    "GB",
                    flush=True,
                )
                publish(
                    extra_set=SETS.index(tag) + 1,
                    extra_layer=int(name[1:3]),
                    extra_epoch=int(name[5:7]),
                    extra_live=int(live),
                    extra_done=done,
                    extra_total=total,
                )
        assert done == total
        save(name, tag, [r for r in payloads if r is not None], live)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="*")
    p.add_argument("--sets", nargs="+", choices=SETS)
    p.add_argument("--rest", type=float, default=0.06)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    doc = locked()
    tags = args.tags or [
        tag
        for tag in TAGS
        if any(
            c["name"] == tag and c["tier"] == "primary"
            for c in doc["selected"]["per_depth"]
        )
    ]
    for tag in tags:
        validate(
            doc,
            tag,
            args.sets or (SETS[:2] if args.live else SETS),
            args.rest,
            args.live,
        )
