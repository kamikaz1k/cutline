"""Sensitivity to errors in word alignment. Never selects cut settings."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from ..earlybird_corpus import pcm
from . import audibility
from .fresh_score import FRESH, labels
from .shared import digest, read, write

PADS = ((120, 0), (0, 120), (120, 120), (240, 240))


def compare(tag):
    cache = read(FRESH / "audibility-asr.json")
    assert cache["pin"]["program"] == digest(Path(audibility.__file__))
    data = labels(tag)
    samples = {}
    refs = []
    for row in data:
        raw = pcm(row)
        stop = len(raw) / 16
        rules = {"uncut": [], "reference": [e["times"] for e in row["events"]]}
        for left, right in PADS:
            rules[f"{left}-{right}"] = [
                [max(0, a - left), min(stop, b + right)] for a, b in rules["reference"]
            ]
        versions = {}
        for name, spans in rules.items():
            wave = audibility.silence(raw, spans)
            key = hashlib.sha256(wave.tobytes()).hexdigest()
            versions[name] = key
            samples.setdefault(key, wave)
        assert all(versions[k] in cache["results"] for k in ("uncut", "reference"))
        refs.append(
            dict(
                labels=[e["label"] for e in row["events"]],
                agrees=row["agrees"],
                variants=versions,
            )
        )
    audibility.recognize(samples, cache["results"], 0.055)
    write(FRESH / "audibility-asr.json", cache)
    res = audibility.summarize(refs, cache["results"])
    counts = Counter()
    for r in refs:
        z = {k: Counter(cache["results"][v]) for k, v in r["variants"].items()}
        counts.update(z["uncut"] & z["reference"] & Counter(r["labels"]))
    print(tag, "recognizable after reference cuts", counts)
    print(tag, {k: v["remaining"] for k, v in res.items()})
    write(
        FRESH / f"bounds-{tag}.json",
        dict(results=res, pin=cache["pin"], byClass=counts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=["held", "other"])
    for tag in p.parse_args().tags:
        compare(tag)
