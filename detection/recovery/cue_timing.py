"""Exploratory, offline timing of candidate clean confusions on training recordings only."""

import argparse
import csv
import io
import tarfile
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from matchbox.vocabulary import words
from scripts.nv_assets import PUBLIC
from scripts.nv_select import classify

from ..bird_data import manifest
from ..bird_io import digest, read
from ..earlybird_corpus import pcm, write
from ..phone_alignment import SETTINGS
from .common import OUT

# Descriptive checks after the aggregate scan. These words never affect detection.
CUES = {
    "shit": ["should", "ship", "share", "she", "shift"],
    "fuck": ["focus", "folks", "fox", "find", "fun"],
    "bitch": ["bit", "big", "business"],
    "damn": ["dan", "down", "dad"],
    "asshole": ["ask", "awesome"],
}
REPORT = OUT / "training-cue-times.json"


def selected_text(ids):
    archive = PUBLIC / "annotations.tar.gz"
    assert digest(archive) == read(OUT / "training-cues.json")["archive"]
    result = {}
    with (
        tarfile.open(archive, "r:gz") as f,
        io.TextIOWrapper(f.extractfile(f.next()), encoding="utf-8-sig") as stream,
    ):
        for row in csv.DictReader(stream):
            ident = row["Document"] + "_" + str(int(row["Part Number"]))
            if ident in ids:
                line = row["text"].replace("’", "'")
                terms = words(line)
                assert classify(line, terms) in ("ordinary", "confusable")
                assert ident not in result
                result[ident] = terms
    if set(result) != ids:
        raise ValueError("Some training annotations were not found")
    return result


def boundaries(decoder, raw, tokens):
    if any(not decoder.lookup_word(w) for w in tokens):
        return None, "out_of_dictionary"
    try:
        decoder.set_align_text(" ".join(tokens))
        for step in range(2):
            if step:
                decoder.set_alignment()
            decoder.start_utt()
            decoder.process_raw(raw, full_utt=True)
            decoder.end_utt()
        result = decoder.get_alignment()
        if result is None:
            return None, "alignment"
        frames = [
            (item.name.split("(")[0], item.start * 10)
            for item in result
            if not item.name.startswith("<")
        ]
    except RuntimeError:
        return None, "alignment"
    if [word for word, t in frames] != tokens:
        return None, "incomplete"
    return frames, "ok"


def coincides(points, clock, phase, samples):
    """Use a broad interval corresponding to the early and middle training targets."""

    def near(t):
        return any(60 <= t - a <= 320 for a in points)

    shifts = range(phase, samples // 16 + 1, 80)
    if not shifts or clock not in shifts:
        raise ValueError("Peak outside the available clock")
    return int(near(clock)), sum(map(near, shifts)) / len(shifts)


def main():
    from pocketsphinx import Decoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pad-ms", type=int, choices=[0, 160], default=0)
    pad = parser.parse_args().pad_ms
    target = REPORT if not pad else REPORT.with_name("training-cue-times-padded.json")
    review = OUT / "training-review.json"
    rows = read(review)["clips"]
    assert all(r["split"] == "train" for r in rows)
    src = {
        "review": digest(review),
        "cues": digest(OUT / "training-cues.json"),
        "engine": version("pocketsphinx"),
        "padMS": pad,
        "code": digest(Path(__file__)),
    }
    if target.exists() and read(target)["source"] == src:
        print("Completed earlier")
        return
    audio = {r["id"]: r for r in manifest("train")}
    terms = selected_text({r["id"] for r in rows})
    decoder = Decoder(**SETTINGS)
    counts = defaultdict(Counter)
    status = Counter()
    examples = []
    for r in rows:
        key = r["id"]
        row = audio[key]
        assert row["sha256"] == r["sha256"] and not row["times"] and row["kind"] == r["kind"]
        candidates = set(terms[key]).intersection(CUES[r["class"]])
        if not candidates:
            continue
        raw = np.pad((pcm(row) * 32768).astype("<i2"), pad * 16).tobytes()
        times, reason = boundaries(decoder, raw, terms[key])
        status[reason] += 1
        for w in sorted(candidates):
            tag = r["class"] + "/" + w
            counts[tag]["clips"] += 1
            if times is None:
                continue
            starts = [start - pad for token, start in times if token == w]
            x = r["best"]
            hit, given_clock = coincides(starts, x["tick"], x["phase"], row["samples"])
            counts[tag].update({"usable": 1, "near": hit, "expected": given_clock})
            examples.append(
                {"id": key, "tag": tag, "starts": starts, "peak": x["tick"], "near": hit}
            )
        if sum(status.values()) % 25 == 0:
            print("Checked", sum(status.values()), "training clips", flush=True)
        time.sleep(0.01)
    write(target, {"source": src, "status": status, "counts": dict(counts), "examples": examples})
    print(dict(status), flush=True)


if __name__ == "__main__":
    main()
