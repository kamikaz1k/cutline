"""Check a self-contained 16-layer detector on recorded 20 ms + 80 ms audio blocks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .compact import DEST, SELECTION, WEIGHTS, factory, load_encoder, load_settings
from .corpus import ROOT, digest, write
from .field import recordings, wave, SETS
from .progress import report
from .replay import order_hash, process, summarize
from .tokens import steps


def setup(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "inputs.json"
    config = dict(
        variant="compact",
        format="bounded-live-1",
        order=order_hash(rows),
        weights=dict(
            selection=digest(DEST / SELECTION),
            encoder=digest((DEST / WEIGHTS).with_suffix(".json")),
        ),
        code={
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "compact_replay",
                "compact",
                "replay",
                "live",
                "fast",
                "field",
                "direct",
                "gate",
                "staged",
                "tokens",
                "compress",
            )
        },
    )
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Compact replay inputs changed")
    write(path, config)


def run(cohort, create):
    rows = recordings(cohort)
    folder = ROOT / "replay/compact" / cohort
    setup(folder, rows)
    total = sum(steps(r["samples"]) for r in rows)
    done = fresh = 0
    start = time.monotonic()
    records, files = [], []
    while len(records) < len(rows):
        offset = len(records)
        meta = folder / f"live-{offset:05}.json"
        path = meta.with_suffix(".npy")
        if not meta.exists():
            items, costs = [], []
            length = 0
            for row in rows[offset:]:
                events, times, elapsed = process(wave(row), create, ("compact",))
                if len(elapsed) != steps(row["samples"]):
                    raise ValueError("Truncated recording")
                items.append(dict(id=row["id"], events=events, times=times))
                costs.append(elapsed)
                length += len(elapsed)
                if length >= 2200:
                    break
            np.save(path, np.concatenate(costs), allow_pickle=False)
            write(meta, dict(rows=items, timing=digest(path)))
            fresh += length
        shard = json.loads(meta.read_text())
        n = len(shard["rows"])
        batch = rows[offset : offset + n]
        if (
            not n
            or digest(path) != shard["timing"]
            or [r["id"] for r in batch] != [r["id"] for r in shard["rows"]]
        ):
            raise ValueError("Bad compact replay shard")
        records.extend(shard["rows"])
        files.append(path)
        done += sum(steps(r["samples"]) for r in batch)
        delta = time.monotonic() - start
        print(
            "compact",
            cohort,
            len(records),
            "/",
            len(rows),
            done,
            "/",
            total,
            round(delta, 1),
            flush=True,
        )
        report(
            phase=9,
            done=done,
            total=total,
            batch=len(records),
            batches=len(rows),
            chunk=80,
            field_set=SETS.index(cohort) + 1,
            field_model=7,
            elapsed=delta,
            eta=delta * (total - done) / max(1, fresh),
        )
    return summarize(folder, rows, records, ("compact",), cohort, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohorts", nargs="+", choices=SETS)
    args = p.parse_args()
    create = factory(load_encoder(), load_settings())
    warm = create()
    for n in (320, 1280, 1280):
        warm.step(np.zeros(n, np.float32))
    for name in args.cohorts:
        run(name, create)


if __name__ == "__main__":
    main()
