"""Materialize only the E02 finalists, with the 20 ms MLX weights used for replay.

An export contains the shared input layers, exactly one speech encoder and one
classifier per distinct development winner. It has no teacher or optimizer.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from detection.cadence.policy import COOLDOWN
from detection.student.evaluate import locked
from detection.student.predict import LOCK, files
from detection.student.shared import SPEECH, digest
from matchbox.vocabulary import CLASSES, LABEL, RATE

DEST = Path("models/detection/earlybird-e02")


def prepare_encoder(base, updated):
    with np.load(base, allow_pickle=False) as source:
        inputs = {k: source[k] for k in source.files if k.startswith("input.")}
        layers = {
            k: (source[k].shape, source[k].dtype)
            for k in source.files
            if k not in inputs
        }
    with np.load(updated, allow_pickle=False) as archive:
        expected = set(layers) if updated != base else set(inputs) | set(layers)
        if len(inputs) != 6 or len(layers) != 48 or set(archive.files) != expected:
            raise ValueError("Incomplete Earlybird encoder or unexpected arrays")
        for key, (shape, dtype) in layers.items():
            candidate = archive[key]
            if (
                candidate.shape != shape
                or candidate.dtype != dtype
                or not np.isfinite(candidate).all()
            ):
                raise ValueError(f"Invalid encoder tensor: {key}")
            inputs[key] = candidate
    return inputs


def materialize(path, content, check):
    if path.exists():
        if path.is_symlink() or path.read_bytes() != content:
            raise ValueError(f"Existing export differs: {path}")
        return
    if check:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_bytes(content)
    temp.replace(path)


def package(tag, folder, check=False):
    updated, head = files(tag)
    tensors = prepare_encoder(SPEECH, updated)
    weights = io.BytesIO()
    np.savez(weights, **tensors)
    packed = folder / "speech.npz"
    materialize(packed, weights.getvalue(), check)
    with np.load(packed, allow_pickle=False) as exported:
        if set(exported.files) != set(tensors):
            raise ValueError("Encoder keys changed during serialization")
        for key, value in tensors.items():
            np.testing.assert_array_equal(value, exported[key])
    classifier = folder / "head.npz"
    materialize(classifier, head.read_bytes(), check)
    with np.load(classifier, allow_pickle=False) as values:
        if (
            values["project.weight"].shape != (256, 1920)
            or values["out.weight"].shape != (90, 256)
            or any(
                k.startswith(("original.", "rapid."))
                or not np.isfinite(values[k]).all()
                for k in values.files
            )
        ):
            raise ValueError("Unexpected classifier export")
    assets = {
        p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in (packed, classifier)
    }
    return {"files": assets, "weightsBytes": sum(r["bytes"] for r in assets.values())}


def main(check=False):
    rules = locked()["primary"]
    if set(rules) != {"100", "250", "500"}:
        raise ValueError("Missing a delay")
    profiles = {}
    models = {}
    for ms, rule in sorted(rules.items()):
        tag = rule["name"]
        if rule["ms"] != int(ms) or rule["hop"] != 20 or rule["tier"] != "primary":
            raise ValueError("Only the development-selected rule is exportable")
        profiles[ms] = {
            k: rule[k]
            for k in (
                "name",
                "hop",
                "ms",
                "mode",
                "smooth",
                "penalty",
                "tier",
                "threshold",
                "extension",
            )
        }
        if tag not in models:
            models[tag] = package(tag, DEST / tag, check)
        print(ms, tag, models[tag]["weightsBytes"], "bytes")
    inventory = {
        "selection": digest(LOCK),
        "sampleRate": RATE,
        "stepSamples": 320,
        "cooldownMs": COOLDOWN,
        "classes": CLASSES,
        "labels": LABEL,
        "rules": profiles,
        "models": models,
    }
    materialize(
        DEST / "detector.json",
        (
            json.dumps(inventory, allow_nan=False, indent=2, sort_keys=True) + "\n"
        ).encode(),
        check,
    )
    print(
        len(models),
        "unique models,",
        sum(v["weightsBytes"] for v in models.values()),
        "total weight bytes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(**vars(p.parse_args()))
