"""CORAAL research-only training and independent word-timed development/test.

Use the Atlanta orthographic transcripts only in training. The two Washington
DC (DCB) evaluation groups use released MFA boundaries; no alignment model is
run on those references here. Never export or publish these audio files.
"""

import argparse
import csv
import io
import json
import random
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch

from scripts.interviews import STORE, DEV, TEST
from .corpora import Aligner, BASE, write_row
from .vocabulary import LABEL, RATE, words

ROOT = BASE / "interviews"


def atl_transcripts():
    with tarfile.open(STORE / "atl.tar.gz") as archive:
        for member in archive:
            if not member.name.endswith(".txt") or "._" in member.name:
                continue
            with io.TextIOWrapper(archive.extractfile(member)) as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            yield Path(member.name).stem, rows


def fetch_samples(file, a, b):
    file.seek(round(a * RATE))
    return file.read(round(b * RATE) - round(a * RATE), dtype="float32")


def atl_references(align, wav, rows):
    """Keep matched contextual speech and negatives from the very same interview."""
    stats = Counter()
    labels, avoid, negatives = [], [], []
    duration = len(wav) / RATE
    for row in rows:
        a, b = float(row["StTime"]), float(row["EnTime"])
        text = row["Content"].replace("’", "'")
        count = sum(w in LABEL for w in words(text))
        if not count:
            if 0.65 < b - a < 4:
                negatives.append((a + b) / 2)
            continue
        stats["tokens"] += count
        # Do not use unclear utterances as negatives, even if alignment fails.
        avoid.append((a, b))
        x, y = max(0.0, a - 0.14), min(duration, b + 0.14)
        if not 0.2 < y - x < 12:
            continue
        signal = fetch_samples(wav, x, y)
        scores = align.infer([signal])[0]
        events = align.align(scores, text)
        if not events or len(events) != count:
            continue
        for event in events:
            length = event["end"] - event["start"]
            if not 0.075 <= length <= 0.98 or event["alignment_score"] < 0.1:
                continue
            labels.append(dict(event, start=x + event["start"], end=x + event["end"]))
    labels.sort(key=lambda e: e["start"])
    stats["accepted"] = len(labels)
    return labels, avoid, negatives, stats


def atl_train(key, rows, align):
    output = ROOT / "train"
    cache = ROOT / (key + "-times.json")
    rng = random.Random("atl-v1-" + key)
    with sf.SoundFile(STORE / (key + ".flac")) as wav:
        duration = len(wav) / RATE
        if cache.exists():
            labels, avoid, candidates, stats = json.loads(cache.read_text())
        else:
            labels, avoid, candidates, stats = atl_references(align, wav, rows)
            cache.write_text(json.dumps((labels, avoid, candidates, stats)))
        count = 0

        def save(a, b, targets):
            nonlocal count
            row = dict(
                source="CORAAL/ATL",
                speaker=key.rsplit("_", 1)[0],
                kind="interview",
                events=[dict(e, start=e["start"] - a, end=e["end"] - a) for e in targets],
                alignment="wav2vec2-ctc",
                offset=a,
                recording=key,
            )
            write_row(output, f"{key}-{count:04}", row, fetch_samples(wav, a, b))
            count += 1

        # Neighboring targets can share a clip. Avoid labelling a second
        # known word as clean, and never put one word in multiple splits.
        i = 0
        while i < len(labels):
            a = max(0.0, labels[i]["start"] - rng.uniform(0.65, 1.65))
            if i:
                a = max(a, (labels[i - 1]["end"] + labels[i]["start"]) / 2)
            j = i + 1
            while j < len(labels) and labels[j]["start"] - labels[j - 1]["end"] < 1.15:
                j += 1
            b = min(duration, labels[j - 1]["end"] + rng.uniform(0.65, 1.65))
            if j < len(labels):
                b = min(b, (labels[j - 1]["end"] + labels[j]["start"]) / 2)
            save(a, b, labels[i:j])
            i = j
        positives = count
        # Balance recording conditions even on interviews with few or no targets.
        rng.shuffle(candidates)
        used = []
        for center in candidates:
            if len(used) >= max(35, positives * 2):
                break
            if center < 1.5 or center + 1.5 > duration or any(abs(center - x) < 3 for x in used):
                continue
            if any(a - 1.85 < center < b + 1.85 for a, b in avoid):
                continue
            save(center - 1.5, center + 1.5, [])
            used.append(center)
        print(key, stats, "positive clips", positives, "negative clips", len(used), flush=True)


def dcb_words(grid):
    """Parse word tiers only. Keep all speakers, including interviewer speech."""
    speakers, events = set(), []
    matches = re.compile(r'xmin = ([0-9.]+)\s+xmax = ([0-9.]+)\s+text = "([^"]*)"')
    for tier in grid.split('name = "')[1:]:
        speaker = tier.split('"', 1)[0]
        if not speaker.endswith(" - words"):
            continue
        speakers.add(speaker[:-8])
        for a, b, token in matches.findall(tier):
            word = token.lower().strip()
            if word in LABEL:
                events.append(dict(word=word, start=float(a), end=float(b)))
    if not speakers or len(events) < 5:
        raise ValueError("Unexpected alignment tiers")
    return speakers, sorted(events, key=lambda e: e["start"])


def partition(duration, events, step=12):
    """Contiguous evaluation clips. Boundaries avoid the labeled terms."""
    a = 0
    while a < duration:
        b = min(a + step, duration)
        if duration - b < 2.0:
            b = duration
        for e in events:
            if e["start"] - 1.25 < b < e["end"] + 1.25:
                b = min(duration, e["end"] + 1.26)
        selected = [
            dict(e, start=e["start"] - a, end=e["end"] - a) for e in events if a <= e["start"] < b
        ]
        if any(e["end"] > b - a + 0.0001 for e in selected):
            raise ValueError("Truncated word")
        yield a, b, selected
        a = b


def dcb():
    speakers = {"dev": set(), "test": set()}
    with zipfile.ZipFile(STORE / "dcb.zip") as archive:
        for key in sorted(DEV | TEST):
            split = "dev" if key in DEV else "test"
            path = STORE / (key + ".flac")
            duration = sf.info(path).duration
            item = next(f for f in archive.namelist() if f.endswith("/" + key + ".TextGrid"))
            people, events = dcb_words(archive.read(item).decode())
            speakers[split].update(people)
            folder = ROOT / split
            folder.mkdir(exist_ok=True, parents=True)
            n = 0
            for i, (a, b, selected) in enumerate(partition(duration, events)):
                n += len(selected)
                row = dict(
                    source="CORAAL/DCB",
                    kind="interview",
                    speaker=key.rsplit("_", 1)[0],
                    split=split,
                    case=f"{key}-{i:04}",
                    seconds=b - a,
                    offset=a,
                    stop=b,
                    audio="../../public/coraal/" + path.name,
                    alignment="CORAAL-MFA",
                    events=selected,
                    recording=key,
                )
                (folder / (row["case"] + ".json")).write_text(json.dumps(row) + "\n")
            if n != len(events):
                raise ValueError("Omitted references")
            print(key, split, n, "targets", round(duration / 60, 1), "min", flush=True)
    overlap = speakers["dev"] & speakers["test"]
    if overlap:
        raise ValueError(f"Shared named speakers {overlap}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("train", "eval"))
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    if a.part == "train":
        aligner = Aligner("cpu")
        for key, rows in atl_transcripts():
            atl_train(key, rows, aligner)
    else:
        dcb()


if __name__ == "__main__":
    main()
