"""Paced, resumable native replay using the same models as build 6.

Produces scores and alert traces only. Never reads word boundaries.
"""

import argparse
import math
import subprocess
import time

from .playlists import FRESH, REFERENCES, TAGS
from .shared import ROOT, digest, publish, read, write

BINARY = ROOT / "StudentReference"
MODELS = ("staged", "rapid")
REPLAY_TAGS = (*TAGS, "mfa", "context")
FULL_REPLAY = ("held", "confusable", "other", "mfa", "ordinary", "long", "context")


def packets(row):
    return math.ceil((row["samples"] + row["shift"] * 16 + 10240) / 1280)


def plan():
    """Keep the same denominator when replay resumes with more speech."""
    records = {}
    for tag in FULL_REPLAY:
        src = FRESH / f"{tag}.json"
        rows = read(src)
        records[tag] = dict(
            playlist=digest(src), rows=len(rows), packets=sum(map(packets, rows))
        )
    total = len(MODELS) * sum(r["packets"] for r in records.values())
    path = FRESH / "replay-plan.json"
    doc = dict(sets=records, models=list(MODELS), packets=total)
    if path.exists():
        assert read(path) == doc
    else:
        write(path, doc)
    publish(replay_all=total)
    print("Full native replay", total, "packets")


def check(row, model):
    path = REFERENCES / model / f"{row['id']}-{row['shift']}.json"
    if not path.is_file():
        return False
    result = read(path)
    assert result["sha256"] == row["sha256"] and result["engine"] == model
    assert result["shift"] == row["shift"] and result["id"] == row["id"]
    assert (
        result["packets"] == packets(row)
        and result["samples"] == row["samples"] + 16 * row["shift"]
    )
    return True


def replay(tags, pause):
    assert digest(BINARY) == read(FRESH / "parity.json")["binary"]
    if tuple(tags) == FULL_REPLAY:
        plan()
    assert 0 <= pause <= 5 and len(tags) == len(set(tags))
    total = 0
    sizes = {}
    records = {}
    for tag in tags:
        path = FRESH / (tag + ".json")
        records[tag] = read(path)
        sizes[tag] = sum(packets(r) for r in records[tag])
        total += len(MODELS) * sizes[tag]
    done = 0
    t0 = time.monotonic()
    for tag in tags:
        for model in MODELS:

            def update(n, tag=tag, model=model, done=done):
                publish(
                    native_total=total,
                    native_done=done + int(n),
                    native_set=REPLAY_TAGS.index(tag) + 1,
                    native_model=MODELS.index(model) + 1,
                )

            rows = records[tag]
            ok = sum(check(row, model) for row in rows)
            print(tag, model, "cached", ok, "of", len(rows))
            if ok < len(rows):
                update(0)
                lengths = [0]
                for r in rows:
                    lengths.append(lengths[-1] + packets(r))
                lookup = {r["id"]: lengths[i] for i, r in enumerate(rows)}
                cmd = [
                    str(BINARY),
                    model,
                    str(FRESH / (tag + ".json")),
                    str(REFERENCES),
                    str(pause),
                ]
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
                    for msg in p.stdout:
                        print(tag, msg.strip(), flush=True)
                        parts = msg.split()
                        if parts[0] != model:
                            continue
                        if parts[-1] == "packets":
                            update(lookup[parts[1]] + int(parts[2]))
                        elif parts[2] == "/":
                            update(lengths[int(parts[1])])
                    if p.wait() != 0:
                        raise RuntimeError("Native replay ended before receipt")
            assert all(check(r, model) for r in rows)
            update(sizes[tag])
            done += sizes[tag]
            write(
                FRESH / f"{tag}-{model}.json",
                dict(
                    binary=digest(BINARY),
                    playlist=digest(FRESH / (tag + ".json")),
                    packets=sizes[tag],
                    rows=len(rows),
                    elapsed=time.monotonic() - t0,
                ),
            )
    print("Saved", done, "packets in", time.monotonic() - t0, "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", choices=REPLAY_TAGS, nargs="+")
    parser.add_argument("--pause", default=0.7, type=float)
    args = parser.parse_args()
    replay(args.tags, args.pause)
