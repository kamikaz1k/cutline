"""Replay the exported weights and rules against the evaluation pipeline on the Mac."""

from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from detection.bird_encoder import encode, quantize
from detection.bird_live import load_head
from detection.cadence.policy import COOLDOWN, Gate
from detection.student.compact import Detector
from detection.student.front import audio_batch, weights
from detection.student.predict import LOCK, logits
from detection.student.shared import ROOT, digest, read, source, write
from matchbox.vocabulary import RATE

DEST = Path("models/detection/earlybird-e02")


def exported(folder, meta):
    counts = Counter()
    for filename, record in meta["files"].items():
        path = folder / filename
        assert (
            path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]
        )
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                value = archive[key]
                counts[value.dtype.name] += value.size
    return weights(folder / "speech.npz"), load_head(folder / "head.npz"), counts


def check():
    manifest = DEST / "detector.json"
    bundle = read(manifest)
    assert bundle["selection"] == digest(LOCK)
    assert bundle["stepSamples"] == 320 and bundle["sampleRate"] == RATE
    assert bundle["cooldownMs"] == COOLDOWN
    _, rows, lens, _ = source("dev")
    kinds = sorted({r["kind"] for r in rows})
    assert len(kinds) == 3
    ids = [
        i
        for kind in kinds
        for i in [j for j, r in enumerate(rows) if r["kind"] == kind][:8]
    ]
    assert len(ids) == 24
    fixtures = [audio_batch([rows[i]], np.array([int(lens[i]) * 4])) for i in ids]
    result = {}
    for tag, meta in bundle["models"].items():
        reference = Detector(tag)
        enc, head, counts = exported(DEST / tag, meta)
        checks = {}
        for ms, cfg in reference.rules.items():
            rule = bundle["rules"][str(ms)]
            assert rule == {k: cfg[k] for k in rule}
            checks[str(ms)] = 0
        ticks = 0
        for raw in fixtures:
            exact = reference.forward(raw[0])[1]
            expected = reference.decisions(exact, None)
            q = quantize(encode(enc, mx.array(raw))[0]).reshape(1, raw.shape[1], 1920)
            scores = np.asarray(logits(head, q.astype(mx.float32)))[0]
            np.testing.assert_array_equal(scores, exact)
            ticks += len(scores)
            for ms in reference.rules:
                gate = Gate(bundle["rules"][str(ms)])
                actual = [
                    a
                    for i, margins in enumerate(scores, 1)
                    if (a := gate.step(margins, i * 20))
                ]
                assert [tuple(a) for a in actual] == [tuple(a) for a in expected[ms]]
                checks[str(ms)] += len(actual)
        result[tag] = {
            "values": counts,
            "clips": len(ids),
            "ticks": ticks,
            "alerts": checks,
        }
        print(tag, result[tag])
        del reference, enc, head
        mx.clear_cache()
    assert set().union(*(r["alerts"] for r in result.values())) == {"100", "250", "500"}
    write(
        ROOT / "bundle-check.json",
        {
            "script": digest(Path(__file__)),
            "bundle": digest(manifest),
            "models": result,
        },
    )


if __name__ == "__main__":
    check()
