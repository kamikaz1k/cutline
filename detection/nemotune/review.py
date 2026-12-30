"""Private local listening review. Select disagreements by a reproducible hash order."""

import base64
import hashlib
import io
import json
import wave
from collections import defaultdict

import numpy as np

from ..bird_player import TEMPLATE, muted_bytes
from ..earlybird_corpus import pcm
from ..recovery.budget import archived
from ..recovery.evaluate import details, same_words
from ..recovery.grading import Corpus, pending
from .evaluate import REPORT, SUMMARY_FILE
from .policy import REFERENCES
from .precision import PRECISION, check_grids
from .predict import predictions
from .shared import ROOT, digest, read, write

DEST = ROOT / "review"
CATEGORIES = (
    ("Grid gain", 2),
    ("Tuned wins", 2),
    ("Prior wins", 2),
    ("New clean", 2),
    ("Saved clean", 2),
    ("New similar", 1),
    ("Saved similar", 1),
)


def examples(d, prior, old, fine):
    # Use only a single timed word per positive clip. A grid gain requires
    # the same alert to go from late to on time with 10 ms mute starts.
    options = defaultdict(list)
    for (before, after), grid in zip(same_words(prior, old), fine["words"], strict=True):
        i = after["clip"]
        if len(d.words[i]) != 1:
            continue
        if not after["accepted"] and grid["accepted"]:
            label = "Grid gain"
        elif after["accepted"] and before["open"]:
            label = "Tuned wins"
        elif before["accepted"] and grid["open"]:
            label = "Prior wins"
        else:
            continue
        options[label].append((i, after["a"], [after["a"], after["b"]]))
    clean, changed = [
        {
            r["clip"]: r["edits"]
            for r in item["clips"]
            if d.rows[r["clip"]]["kind"] != "target" and r["edits"]
        }
        for item in (prior, old)
    ]
    for i in sorted(clean.keys() ^ changed.keys()):
        kind = "clean" if d.rows[i]["kind"] == "ordinary" else "similar"
        label = ("New " if i in changed else "Saved ") + kind
        opts = changed if i in changed else clean
        options[label].append((i, opts[i][0][0], None))
    chosen = []
    used = set()
    for label, n in CATEGORIES:
        available = options[label].copy()
        for _ in range(n):
            index, start, target = r = min(
                available, key=lambda v: (d.rows[v[0]]["speaker"] in used, d.rows[v[0]]["sha256"])
            )
            available.remove(r)
            used.add(d.rows[index]["speaker"])
            chosen.append((label, index, int(start), target))
    return chosen


def main():
    summary = read(SUMMARY_FILE)
    grid = read(PRECISION)
    assert digest(SUMMARY_FILE) == grid["source"]
    prior = details(REFERENCES[250], 250)
    assert prior["stats"] == summary["baselines"]["250"][REFERENCES[250]]
    old = read(REPORT / "tuned-matched-250.json")
    recipe = summary["results"]["250"]["tuned-matched"]
    assert old["stats"] == recipe["stats"]
    d = Corpus("test")
    cfg = recipe["setting"]
    d.m = predictions("test", cfg["name"])
    fine = check_grids(d, old, 250, cfg["extension"], pending(archived(d) + 1.0, d.lens))
    assert fine["stats"] == grid["results"]["250"]["matched"]["stats"]
    edits = {
        name: {r["clip"]: r["edits"] for r in rec["clips"]}
        for name, rec in (("direct", prior), ("coarse", old), ("fine", fine))
    }
    clips = []
    cuts = {method: [] for method in edits}
    ids = []
    raw = bytearray()
    source = examples(d, prior, old, fine)
    for label, i, center, target in source:
        row = d.rows[i]
        dur = row["samples"] // 16
        length = min(4200, dur)
        start = max(0, min(dur - length, center - 1650))
        stop = start + length
        offset = len(raw) // 32
        x = pcm(row)[16 * start : 16 * stop]
        assert len(x) == length * 16
        raw.extend((x * 32768).astype("<i2").tobytes())
        raw.extend(bytes(200 * 32))

        def translate(value, start=start, stop=stop, offset=offset):
            return int(max(start, min(value, stop)) - start + offset)

        if target:
            assert start <= target[0] < target[1] <= stop
        clips.append(
            {
                "a": offset,
                "b": offset + length,
                "target": list(map(translate, target)) if target else None,
                "label": label,
            }
        )
        ids.append({"clip": i, "sha": row["sha256"], "offset": start, "ms": length, "label": label})
        for name, spans in edits.items():
            for a, b in spans.get(i, []):
                if a < stop and b > start:
                    cuts[name].append([translate(a), translate(b)])
    assert len(clips) == len({r["clip"] for r in ids}) == 12
    assert cuts["coarse"] != cuts["fine"]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(raw)
    track = buffer.getvalue()
    assert track[44:] == raw
    fingerprints = {}
    for name, spans in cuts.items():
        edited = muted_bytes(track, spans)
        values = np.frombuffer(edited[44:], "<i2")
        assert np.all((values == 0) | (values == np.frombuffer(raw, "<i2")))
        fingerprints[name] = hashlib.sha256(edited).hexdigest()
    payload = {
        "review": True,
        "clips": clips,
        "edits": {"250": cuts},
        "audio": base64.b64encode(track).decode("ascii"),
    }
    html = TEMPLATE.read_text()
    assert html.count("__LOCAL_MIX__") == 1
    DEST.mkdir(exist_ok=True)
    page = DEST / "index.html"
    page.write_text(
        html.replace(
            "__LOCAL_MIX__", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
        )
    )
    write(
        DEST / "evidence.json",
        {
            "inputs": digest(PRECISION),
            "html": digest(page),
            "renders": fingerprints,
            "cases": ids,
            "groups": len({d.rows[i]["speaker"] for _, i, _, _ in source}),
        },
    )
    print("Verified", len(clips), "excerpts", len(raw) / 32000, "seconds", page)


if __name__ == "__main__":
    main()
