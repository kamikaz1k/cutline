"""Recheck adaptive Earlybird trigger candidates on the original single-stream kernels."""

import argparse
import time
from pathlib import Path

import numpy as np

from ..bird_policy import values
from ..earlybird_corpus import pcm
from ..recovery.grading import adaptive
from ..recovery.observations import capture_stream, setup, verify
from .bird_offsets import HOME, MARGIN, alarms, compare_zero, completed, info, scores
from .paths import digest, publish, read, write
from .shifted import SHIFTS

SOURCE = HOME / "batch.json"
SERIAL = HOME / "serial.json"
CHUNK = 32
DELAY_MS = 100


def input_id():
    completed()
    return {
        "batch": digest(SOURCE),
        "file": digest(Path(__file__)),
        "margin": MARGIN,
        "reader": digest(Path(__file__).with_name("bird_offsets.py")),
    }


def candidates(m, off, lens):
    _, peak, _ = alarms(m, off, lens)
    rule = adaptive(DELAY_MS)["rule"]
    return np.flatnonzero(peak >= rule["threshold"] - MARGIN)


def checked(phase):
    receipt = read(SERIAL)
    assert receipt["source"] == input_id()
    _, rows, lens, off = info()
    if phase == 0:
        return verify("test", rows)["m"]
    raw = scores(phase)
    ids = candidates(raw, off, lens)
    pos = 0
    report = receipt["results"][str(phase)]
    for part, h in report["hashes"].items():
        target = HOME / part
        assert target.parent == HOME and digest(target) == h
        with np.load(target, allow_pickle=False) as file:
            batch = file["indices"]
            np.testing.assert_array_equal(batch, ids[pos : pos + len(batch)])
            cursor = 0
            data = file["scores"]
            for i in batch:
                n = lens[i]
                raw[off[i] : off[i] + n] = data[cursor : cursor + n]
                cursor += n
            assert len(data) == cursor
            pos += len(batch)
    assert pos == len(ids) == report["selected"]
    return raw


def capture(rest):
    from ..bird_live import blocks

    source = input_id()
    _, rows, lens, off = info()
    zero = compare_zero(rows, off, lens)
    print("Original score drift", zero, flush=True)
    if SERIAL.exists():
        assert read(SERIAL)["source"] == source
        for p in SHIFTS:
            checked(p)
        return
    selected = {}
    frames = 0
    for p in SHIFTS:
        ids = candidates(scores(p), off, lens)
        frames += int(lens[ids].sum())
        selected[p] = ids
    total = sum(map(len, selected.values()))
    print("Review", total, "potential trigger clips", frames, "ticks", flush=True)
    done = ticks = 0
    publish(bird_serial=1, bird_verified=0, bird_selected=total, bird_left=0)
    model = setup()
    stream = capture_stream(model)
    rule = adaptive(DELAY_MS)["rule"]
    # Check the exact runtime against a deterministic sample of the original serial scores.
    original = verify("test", rows)["m"]
    probes = np.linspace(0, len(rows) - 1, 8, dtype=int)
    for i in probes:
        x = blocks(pcm(rows[i]), int(lens[i]))
        _, m = stream(x)
        np.testing.assert_array_equal(m, original[off[i] : off[i] + lens[i]])
    print("Original stream matched", len(probes), "full traces", flush=True)
    stamp = HOME / "review-inputs.json"
    if stamp.exists():
        assert read(stamp) == source
    else:
        write(stamp, source)
    start = time.monotonic()
    results = {}
    for p, ids in selected.items():
        hashes = {}
        raw = scores(p)
        largest = 0.0
        for j in range(0, len(ids), CHUNK):
            group = ids[j : j + CHUNK]
            path = HOME / f"serial-{p}-{j:04d}.npz"
            marker = path.with_suffix(".json")
            if not marker.exists():
                out = []
                for i in group:
                    x = blocks(np.pad(pcm(rows[i]), (16 * p, 0)), int(lens[i]))
                    _, z = stream(x)
                    assert z.shape == (lens[i], 8, 5) and np.isfinite(z).all()
                    out.append(z)
                    if rest:
                        time.sleep(rest)
                with path.with_suffix(".partial").open("wb") as fp:
                    np.savez(fp, indices=group, scores=np.concatenate(out))
                path.with_suffix(".partial").replace(path)
                write(marker, {"sha": digest(path)})
            hashes[path.name] = digest(path)
            assert hashes[path.name] == read(marker)["sha"]
            with np.load(path, allow_pickle=False) as pack:
                np.testing.assert_array_equal(pack["indices"], group)
                trace = pack["scores"]
                prior = np.concatenate([raw[off[i] : off[i] + lens[i]] for i in group])
                assert trace.shape == prior.shape
                offsets = lens[group].cumsum() - lens[group]
                a, _ = values(prior, offsets, rule)
                b, _ = values(trace, offsets, rule)
                largest = max(largest, float(np.abs(a - b).max()))
                ticks += len(trace)
            done += len(group)
            elapsed = time.monotonic() - start
            eta = elapsed * (frames - ticks) / ticks
            publish(bird_verified=done, bird_left=eta)
            if j % (CHUNK * 4) == 0 or done == total:
                print(
                    "Serial",
                    p,
                    done,
                    total,
                    "max score difference",
                    round(largest, 3),
                    round(elapsed, 1),
                    "s",
                    flush=True,
                )
        assert largest < MARGIN
        results[p] = {"selected": len(ids), "peak": largest, "hashes": hashes}
    assert ticks == frames and done == total
    write(
        SERIAL,
        {
            "source": source,
            "results": results,
            "probes": len(probes),
            "zero": zero,
            "ticks": ticks,
            "seconds": time.monotonic() - start,
        },
    )
    publish(bird_serial=0, bird_checked=1, bird_left=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rest", default=0.025, type=float)
    capture(parser.parse_args().rest)
