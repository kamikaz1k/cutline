"""Estimate the end of phone one for an offline listening criterion.

The streaming model never reads these alignments. Store only times, counts
and source hashes. The order is the timed subset of the existing test file.
"""

from collections import Counter
import hashlib
from importlib.metadata import version
import json
import time

import numpy as np

from matchbox.vocabulary import LABEL
from scripts.nv_select import PLAN, key
from .corpus import ROOT, audio, dataset, digest, write

FILE = ROOT / "phone-anchors.json"
INITIAL = ("", "F", "SH", "B", "AE", "D")
SETTINGS = dict(
    lm=None,
    loglevel="FATAL",
    beam=1e-90,
    wbeam=1e-75,
    pbeam=1e-90,
    fsgusefiller=True,
    fsgusealtpron=False,
    cmn="batch",
)


def align(decoder, pcm, tokens, pad):
    """Return a (start, first phone end, word end) triple per target, in ms."""
    if any(not decoder.lookup_word(t) for t in tokens):
        return None, "unknown"
    data = np.pad(pcm, pad * 16).tobytes()
    try:
        decoder.set_align_text(" ".join(tokens))
        for step in range(2):
            if step:
                decoder.set_alignment()
            decoder.start_utt()
            decoder.process_raw(data, full_utt=True)
            decoder.end_utt()
        alignment = decoder.get_alignment()
        if alignment is None:
            return None, "no_path"
        seen = []
        marks = []
        for item in alignment:
            token = item.name.split("(")[0]
            if token.startswith("<"):
                continue
            seen.append(token)
            if token not in LABEL:
                continue
            phones = list(item)
            if len(phones) < 2 or phones[0].name != INITIAL[LABEL[token]]:
                return None, "pronunciation"
            first, second = phones[:2]
            if first.start != item.start or first.start + first.duration != second.start:
                return None, "noncontiguous"
            frames = (item.start, second.start, item.start + item.duration)
            if not frames[0] < frames[1] < frames[2]:
                return None, "invalid"
            marks.append([10 * f - pad for f in frames])
    except RuntimeError:
        return None, "no_path"
    if seen != tokens:
        return None, "incomplete"
    return marks, "usable"


def isolate(decoder, pcm, word, start, end):
    if start < 0 or end <= start or end * 16 > len(pcm):
        # Millisecond references may round past the last PCM sample. Preserve
        # the reference as recorded and withhold additional credit here.
        return None, "outside_clip"
    result, status = align(decoder, pcm[16 * start : 16 * end], [word], 80)
    if result is None:
        return None, status
    transition = start + result[0][1]
    if not start < transition < end:
        return None, "outside"
    return transition, status


def agrees(mark, transition, context):
    if transition is None or context is None:
        return False
    start, stop = mark
    a, t, b = context
    return (
        abs(start - a) <= 80
        and abs(stop - b) <= 80
        and abs(t - transition) <= 40
        and start < t < stop
    )


def anchors(rows, file=FILE):
    data = json.loads(file.read_text())
    if data["source"] != digest(ROOT / "test.jsonl"):
        raise ValueError("Mismatched timing source")
    out = {}
    for r, marks in zip((r for r in rows if r["times"]), data["timings"], strict=True):
        for (a, b), (transition, context) in zip(r["times"], marks, strict=True):
            if transition is not None and not a < transition < b:
                raise ValueError("Impossible phone endpoint")
            if context is not None and not context[0] < context[1] < context[2]:
                raise ValueError("Nonmonotone context alignment")
        out[r["id"]] = marks
    return out


def main():
    from pocketsphinx import Decoder

    if version("pocketsphinx") != "5.1.1":
        raise ValueError("Use the pinned PocketSphinx wheel")
    plan = {
        key(v): v["text"].split()
        for v in json.loads(PLAN.read_text())["rows"]
        if v["kind"] == "target" and v["split"] == "test"
    }
    timed = [r for r in dataset("test") if r["times"]]
    iso, whole = Decoder(**SETTINGS), Decoder(**SETTINGS)
    for decoder in (iso, whole):
        if decoder.config["frate"] != 100 or decoder.config["samprate"] != 16000:
            raise ValueError("Unexpected alignment grid")
    timings = []
    clips, words = Counter(), Counter()
    begin = time.monotonic()
    for num, r in enumerate(timed, 1):
        tokens = plan[r["id"]]
        pcm = (audio(r) * 32768).astype("<i2")
        if [w for w in tokens if w in LABEL] != r["words"]:
            raise ValueError("Changed transcript")
        if hashlib.sha256(pcm.tobytes()).hexdigest() != r["sha256"]:
            raise ValueError("Changed PCM")
        contextual, status = align(whole, pcm, tokens, 160)
        clips[status] += 1
        if contextual is None:
            contextual = [None] * len(r["words"])
        links = []
        for word, span, other in zip(r["words"], r["times"], contextual, strict=True):
            transition, reason = isolate(iso, pcm, word, *span)
            words[reason] += 1
            links.append([transition, other])
        timings.append(links)
        if num % 50 == 0 or num == len(timed):
            print(
                num, "/", len(timed), "clips", round(time.monotonic() - begin, 1), "s", flush=True
            )
    result = dict(
        source=digest(ROOT / "test.jsonl"),
        plan=digest(PLAN),
        settings=SETTINGS,
        pocketsphinx=version("pocketsphinx"),
        word_counts=dict(words),
        clip_counts=dict(clips),
        timings=timings,
    )
    if not words["usable"] or not clips["usable"]:
        raise ValueError("No usable alignments")
    if FILE.is_file() and result != json.loads(FILE.read_text()):
        raise ValueError("Stored timings differ")
    write(FILE, result)
    print("word spans", words, "whole clips", clips)


if __name__ == "__main__":
    main()
