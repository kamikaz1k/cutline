"""Eight private, two-second listening examples chosen by a transparent fixed rule."""

import base64
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..earlybird_corpus import pcm
from ..nemotune.prepare import inputs
from ..recovery.budget import archived
from ..recovery.continuous import audio
from ..recovery.evaluate import same_words
from ..recovery.grading import Corpus
from ..recovery.stream_audit import corresponding
from .artifacts import LOCK, locked
from .evaluate import RESULT, artifact, references
from .paths import BUDGETS, ROOT, digest, read, write

REVIEW = ROOT / "review.json"
LENGTH = 32000


def clip_edits(intervals, offset):
    out = []
    for a, b in intervals:
        i = max(0, round(a * 16) - offset)
        j = min(LENGTH, round(b * 16) - offset)
        if i < j:
            out.append([i, j])
    return out


def sign(raw):
    return hashlib.sha256(raw).hexdigest()


def audio_clip(row, start):
    y = np.rint(pcm(row) * 32768).astype("<i2")
    assert sign(y) == row["sha256"]
    return y[start : start + LENGTH]


def select():
    locked()
    base = Corpus("test")
    prior = references(base, archived(base) + 1)
    exclude = corresponding(base.rows, audio("mix")[0])
    assert len(exclude) == 12
    possibilities = defaultdict(list)
    for ms in BUDGETS:
        a, b = prior[10, ms]["prior"], read(artifact(10, ms, "fast-primary"))
        cuts = [{c["clip"]: c["edits"] for c in rec["clips"]} for rec in (a, b)]
        for x, y in same_words(a, b):
            i = y["clip"]
            if i in exclude or len(base.words[i]) != 1 or base.rows[i]["samples"] < LENGTH:
                continue
            if x["accepted"] == y["accepted"] or x["usable"] == y["usable"]:
                continue
            gain = y["accepted"] == 1
            if (
                ms == 100
                and gain
                and not (y["t"] - y["a"] == 200 and y["p"] - y["a"] == 130 and y["latency"] == 208)
            ):
                continue
            if y["b"] - y["a"] > 1000:
                continue
            left = round(y["a"] * 16) - 11200
            start = max(0, min(left, base.rows[i]["samples"] - LENGTH))
            if start + LENGTH < y["b"] * 16:
                continue
            choices = [clip_edits(v.get(i, []), start) for v in cuts]
            assert choices[0] != choices[1]
            possibilities[ms, gain].append((i, start, choices))
        if ms == 250:
            for i in set(cuts[0]) ^ set(cuts[1]):
                row = base.rows[i]
                if i in exclude or row["kind"] != "ordinary" or row["samples"] < LENGTH:
                    continue
                first, second = (v.get(i, []) for v in cuts)
                if len(first) + len(second) != 1:
                    continue
                a0, a1 = (first or second)[0]
                start = max(0, min(round((a0 + a1) * 8) - LENGTH // 2, row["samples"] - LENGTH))
                choices = [clip_edits(v, start) for v in (first, second)]
                if choices[0] != choices[1]:
                    possibilities["control", bool(first)].append((i, start, choices))
    used = set()
    chosen = []
    for kind in (100, 250, 500, "control"):
        for gain in (True, False):
            options = possibilities[kind, gain]
            assert options, (kind, gain)
            i, start, edits = min(
                options,
                key=lambda r: (base.rows[r[0]]["speaker"] in used, base.rows[r[0]]["sha256"]),
            )
            used.add(base.rows[i]["speaker"])
            x = audio_clip(base.rows[i], start)
            assert len(x) == LENGTH
            hashes = []
            for spans in edits:
                y = x.copy()
                for begin, end in spans:
                    y[begin:end] = 0
                hashes.append(sign(y))
            assert hashes[0] != hashes[1]
            chosen.append(
                {
                    "clip": i,
                    "start": start,
                    "edits": edits,
                    "renders": hashes,
                    "delay": 250 if kind == "control" else kind,
                    "control": kind == "control",
                    "newWon": gain,
                    "candidates": len(options),
                }
            )
    assert len({v["clip"] for v in chosen}) == 8
    chosen.sort(key=lambda v: base.rows[v["clip"]]["sha256"])
    write(
        REVIEW,
        {
            "source": digest(RESULT),
            "lock": digest(LOCK),
            "code": digest(Path(__file__)),
            "groups": len(used),
            "selected": chosen,
        },
    )
    print(
        "Saved",
        len(chosen),
        "examples from",
        len(used),
        "groups",
        [v["candidates"] for v in chosen],
    )


def examples():
    rec = read(REVIEW)
    assert rec["source"] == digest(RESULT) and rec["lock"] == digest(LOCK)
    assert rec["code"] == digest(Path(__file__))
    rows = inputs("test")
    out = []
    for selected in rec["selected"]:
        x = audio_clip(rows[selected["clip"]], selected["start"])
        assert len(x) == LENGTH
        for spans, fingerprint in zip(selected["edits"], selected["renders"], strict=True):
            y = x.copy()
            for a, b in spans:
                assert 0 <= a < b <= LENGTH
                y[a:b] = 0
            assert sign(y) == fingerprint
        out.append({k: selected[k] for k in ("edits", "delay", "control", "newWon")})
        out[-1]["samples"] = base64.b64encode(x.tobytes()).decode("ascii")
    assert len(out) == 8
    return out


if __name__ == "__main__":
    select()
    examples()
