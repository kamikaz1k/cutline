"""Offline cross-checks, resumable per recording part. This script requires MLX Audio."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from itertools import groupby
import json
import os
import random
import re
import time
import wave

import numpy as np

from matchbox.vocabulary import RATE, WORDS, words
from .nv_assets import ASSETS, MODELS
from .nv_select import PLAN, RELATED, digest, key, part_file, path_for, targets
from .nv_transfer import BASE, PARTS

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ALGORITHM = "nv-1"
TOKEN = re.compile("[a-z]+(?:'[a-z]+)*")


def parakeet_marks(result):
    """Return only target spans. Join subword tokens before word matching."""
    tokens = [tok for sentence in result.sentences for tok in sentence.tokens]
    chunks = [tok.text.lower().replace("’", "'") for tok in tokens]
    owner = [i for i, chunk in enumerate(chunks) for _ in chunk]
    out = []
    for m in TOKEN.finditer("".join(chunks)):
        if m.group() not in WORDS:
            continue
        first = tokens[owner[m.start()]]
        last = tokens[owner[m.end() - 1]]
        out.append(
            dict(
                word=m.group(),
                start=round(first.start, 3),
                end=round(last.start + last.duration, 3),
            )
        )
    return out


def recognizer_vote(result, row):
    text = result.text.replace("’", "'")
    tokens = words(text)
    hits = targets(tokens)
    out = dict(asr=hits, related=bool(RELATED.search(text)), nwords=len(tokens))
    if row["kind"] == "target":
        parts = parakeet_marks(result)
        out.update(
            marks=parts if [r["word"] for r in parts] == hits else [],
            similarity=round(
                SequenceMatcher(
                    None, row["text"].split(), tokens, autojunk=False
                ).ratio(),
                3,
            ),
        )
    return out


def align_targets(result, row):
    events = [
        dict(word=it.text.lower(), start=it.start_time, end=it.end_time)
        for it in result.items
        if it.text.lower() in WORDS
    ]
    if [e["word"] for e in events] != targets(row["text"].split()):
        return [], "sequence"
    prev = 0
    for e in events:
        if e["start"] < prev or e["end"] > row["seconds"] + 0.081:
            return [], "outside"
        e["end"] = min(e["end"], row["seconds"])
        if not 0.059 <= e["end"] - e["start"] <= 1.281:
            return [], "length"
        prev = e["end"]
    return events, None


def audio(row):
    with wave.open(str(path_for(row)), "rb") as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Unexpected WAV format")
        x = (
            np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(
                np.float32
            )
            / 32768
        )
    if len(x) != round(row["seconds"] * RATE):
        raise ValueError("Stale duration for " + key(row))
    return x


def labels_file(i):
    return BASE / f"labels-{i}.jsonl"


def read_labels(i):
    f = labels_file(i)
    if not f.exists():
        return {}
    data = {}
    for line in f.read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            raise ValueError(
                f"Interrupted record at end of {f} — discard only the final partial line"
            )
        item = json.loads(line)
        if item["version"] != ALGORITHM or item["key"] in data:
            raise ValueError("Stale or repeated labels")
        data[item["key"]] = item
    return data


def input_rows(index, plan, plan_sha):
    part = json.loads(part_file(index).read_text())
    if part["plan"] != plan_sha or part["source"] != PARTS[index][1]:
        raise ValueError("Wrong input metadata")
    return [
        plan[detail["key"]] | detail for detail in part["rows"] if detail["duration_ok"]
    ]


def enable_equal_length_batches(asr):
    """MLX Audio 0.4.5 emits one shared PE table but reshapes it as B x T x D."""
    import mlx.core as mx
    import mlx.nn as nn

    class BatchPositions(nn.Module):
        def __init__(self, source):
            super().__init__()
            self.source = source

        def __call__(self, x, offset=0):
            x, positions = self.source(x, offset=offset)
            if positions.shape[0] == 1 and x.shape[0] > 1:
                positions = mx.broadcast_to(
                    positions, (x.shape[0], *positions.shape[1:])
                )
            return x, positions

    asr.encoder.pos_enc = BatchPositions(asr.encoder.pos_enc)


def grouped(rows, batch):
    # Only group exactly equal lengths. No padding or speech concatenation.
    for _, group in groupby(
        sorted(rows, key=lambda r: r["seconds"]), key=lambda r: r["seconds"]
    ):
        same = list(group)
        for i in range(0, len(same), batch):
            yield same[i : i + batch]


def run(index, asr, aligner, plan, plan_sha, batch, limit):
    import mlx.core as mx
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

    rows = input_rows(index, plan, plan_sha)
    cache = read_labels(index)
    if any(
        cache[key(r)]["sha256"] != r["sha256"] or cache[key(r)]["plan"] != plan_sha
        for r in rows
        if key(r) in cache
    ):
        raise ValueError("Stale input or labels")
    rows = [r for r in rows if key(r) not in cache]
    if limit:
        rng = random.Random(71 + index)
        rows = [
            r
            for kind in ("target", "ordinary", "confusable")
            for r in rng.sample(
                [c for c in rows if c["kind"] == kind],
                k=min(limit, sum(c["kind"] == kind for c in rows)),
            )
        ]
    start = time.monotonic()
    n = 0
    summary = Counter()
    print("part", index, "remaining", len(rows), "cached", len(cache), flush=True)
    with labels_file(index).open("a") as dest:
        for positive in (True, False):
            todo = [r for r in rows if (r["kind"] == "target") == positive]
            for group in grouped(todo, batch):
                waves = [audio(r) for r in group]
                features = [
                    log_mel_spectrogram(
                        mx.array(x, dtype=mx.float16), asr.preprocessor_config
                    )
                    for x in waves
                ]
                outputs = asr.decode(mx.concatenate(features, axis=0))
                if len(outputs) != len(group):
                    raise ValueError("Missing recognition output")
                for result, x, r in zip(outputs, waves, group, strict=True):
                    label = dict(
                        key=key(r), sha256=r["sha256"], plan=plan_sha, version=ALGORITHM
                    )
                    label.update(recognizer_vote(result, r))
                    if positive:
                        aligned = aligner.generate(
                            x, text=r["text"], language="English"
                        )
                        label["events"], label["alignment_error"] = align_targets(
                            aligned, r
                        )
                        summary.update(
                            targets=1,
                            agreed=int(label["asr"] == targets(r["text"].split())),
                            valid=int(bool(label["events"])),
                        )
                    else:
                        summary.update(
                            controls=1,
                            disputed=int(
                                bool(
                                    label["asr"]
                                    or label["related"]
                                    or not label["nwords"]
                                )
                            ),
                        )
                    dest.write(json.dumps(label, separators=(",", ":")) + "\n")
                    n += 1
                    if n % 300 == 0 or n in {12, 60, len(rows)}:
                        dest.flush()
                        print(
                            index,
                            n,
                            len(rows),
                            dict(summary),
                            round(time.monotonic() - start, 1),
                            "s",
                            round(mx.get_peak_memory() / 1e9, 2),
                            "GB peak",
                            flush=True,
                        )
                dest.flush()
                if n % 100 < batch:
                    mx.clear_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=int, nargs="+", choices=range(len(PARTS)))
    parser.add_argument("--batch", type=int, default=12, choices=range(1, 33))
    parser.add_argument(
        "--sample", type=int, default=0, help="Optional pilot size per stratum"
    )
    parser.add_argument(
        "--wait-minutes",
        type=int,
        default=0,
        help="Maximum wait for each upstream import",
    )
    args = parser.parse_args()
    import mlx.core as mx
    from mlx_audio.stt import load_model

    mx.set_cache_limit(1024**3)
    plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    plan_sha = digest(PLAN)
    asr = load_model(str((ASSETS / MODELS["asr"]).resolve()))
    asr.set_dtype(mx.float16)
    mx.eval(asr.parameters())
    if args.batch > 1:
        enable_equal_length_batches(asr)
    aligner = load_model(str((ASSETS / MODELS["aligner"]).resolve()))
    print("Local labeling models ready", flush=True)
    for i in args.parts:
        deadline = time.monotonic() + 60 * args.wait_minutes
        if not part_file(i).exists():
            print("Waiting for archive import", i, flush=True)
        while not part_file(i).exists() and time.monotonic() < deadline:
            time.sleep(5)
        run(i, asr, aligner, plan, plan_sha, args.batch, args.sample)


if __name__ == "__main__":
    main()
