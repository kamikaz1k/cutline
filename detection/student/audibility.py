"""Secondary test of target recognition after a literal mute, local only.

Keep the original ASR response and upper-bound reference mute as controls.
These are recognition counts, not human judgments. Never feed them to fitting.
"""

import argparse
import hashlib
import time
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL, words
from scripts.nv_assets import ASSETS, MODELS
from scripts.nv_label import enable_equal_length_batches
from ..earlybird_corpus import pcm
from .fresh_score import FRESH, GRADES, labels
from .shared import BUDGETS, digest, read, write


def silence(x, spans):
    out = x.copy()
    for a, b in spans:
        lo, hi = round(16 * a), round(16 * b)
        assert 0 <= lo < hi <= len(x) + 16
        out[lo:hi] = 0
    return out


def material(tag, methods):
    data = labels(tag)
    variants = {}
    for method in methods:
        for ms in (500,) if method == "direct" else BUDGETS:
            meta = read(GRADES / f"{method}-{tag}.json")[str(ms)]["app"]
            file = GRADES / meta["file"]
            assert digest(file) == meta["sha"]
            variants[f"{method}-{ms}"] = {
                c["id"]: c["cuts"] for c in read(file)["clips"]
            }
    samples, refs = {}, []
    for r in data:
        x = pcm(r)
        rules = {"uncut": [], "reference": [e["times"] for e in r["events"]]}
        rules.update({k: cuts[r["id"]] for k, cuts in variants.items()})
        outputs = {}
        for name, spans in rules.items():
            y = silence(x, spans)
            h = hashlib.sha256(y.tobytes()).hexdigest()
            samples.setdefault(h, y)
            outputs[name] = h
        refs.append(
            dict(
                labels=[e["label"] for e in r["events"]],
                agrees=r["agrees"],
                variants=outputs,
            )
        )
    return samples, refs


def recognize(samples, results, rest):
    import mlx.core as mx
    from mlx_audio.stt import load_model
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

    pending = sorted(set(samples) - set(results), key=lambda k: (len(samples[k]), k))
    if not pending:
        return
    mx.set_cache_limit(180 * 2**20)
    model = load_model(str((ASSETS / MODELS["asr"]).resolve()))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    enable_equal_length_batches(model)
    i = 0
    while i < len(pending):
        j = i + 1
        while j < min(len(pending), i + 4) and len(samples[pending[j]]) == len(
            samples[pending[i]]
        ):
            j += 1
        hashes = pending[i:j]
        mels = [
            log_mel_spectrogram(
                mx.array(samples[k], dtype=mx.float16), model.preprocessor_config
            )
            for k in hashes
        ]
        votes = model.decode(mx.concatenate(mels, axis=0))
        for key, v in zip(hashes, votes, strict=True):
            results[key] = [
                LABEL[w] for w in words(v.text.replace("’", "'")) if w in LABEL
            ]
        if j // 40 != i // 40 or j == len(pending):
            print("Re-transcribed", j, "/", len(pending), "unique clips")
        i = j
        time.sleep(rest)


def summarize(refs, results):
    names = list(refs[0]["variants"])
    totals = {key: Counter() for key in names}
    for row in refs:
        v = {k: Counter(results[h]) for k, h in row["variants"].items()}
        truth = Counter(row["labels"])
        heard = v["uncut"] & truth
        for key, slots in v.items():
            after = heard & slots
            totals[key].update(
                targets=truth.total(),
                heard=heard.total(),
                remaining=after.total(),
                introduced=(slots - v["uncut"]).total(),
                agreed=row["agrees"] * heard.total(),
                remainingAgreed=row["agrees"] * after.total(),
                wholeRestored=(v["reference"] & after).total(),
            )
    assert totals["uncut"]["heard"] == totals["uncut"]["remaining"]
    return totals


def main(tags, methods, rest):
    path = FRESH / "audibility-asr.json"
    pin = dict(program=digest(Path(__file__)), model=MODELS["asr"])
    cache = read(path) if path.exists() else dict(pin=pin, results={})
    assert pin == cache["pin"]
    for tag in tags:
        samples, refs = material(tag, methods)
        recognize(samples, cache["results"], rest)
        write(path, cache)
        results = summarize(refs, cache["results"])
        write(FRESH / f"audibility-{tag}.json", dict(results=results, source=pin))
        print(
            tag,
            "before",
            results["uncut"]["heard"],
            "of",
            results["uncut"]["targets"],
            "remaining",
            {k: v["remaining"] for k, v in results.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=["held", "other"])
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["staged", "rapid", "direct", "student", "acoustic"],
        default=["staged", "rapid", "direct"],
    )
    p.add_argument("--rest", type=float, default=0.065)
    main(**vars(p.parse_args()))
