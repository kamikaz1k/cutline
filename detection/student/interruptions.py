"""Classify unmatched alerts on uninterrupted audio, without changing the score.

Use the provider’s timing plus a second offline ASR pass. Mark nearby inflections
and compounds as ambiguous. Never drop them from the primary alert totals.
"""

import argparse
import json
import re
import tarfile
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL, words
from scripts.nv_assets import ASSETS, MODELS
from scripts.nv_label import TOKEN, enable_equal_length_batches
from .conversations import FILES, FOLDER, INDEX
from .fresh_score import EXT, GRADES, FRESH, span, trace
from .shared import BUDGETS, digest, read, write

COMPOUND = re.compile("fuck|fuk|shit|bitch|asshole|damn|arsehole")
PROXIMITY = 120
CROP_MS = 4000


def vocabulary(word):
    if word in LABEL:
        return "exact"
    if COMPOUND.search(word):
        return "related"
    return None


def aligned_provider():
    result = {}
    for file in FILES:
        with tarfile.open(FOLDER/file) as handle:
            for item in handle:
                if not item.name.endswith(".json"):
                    continue
                meta = json.load(handle.extractfile(item))
                key = meta["conversation_id"]
                tracks = []
                for side in meta["transcripts"].values():
                    for word in side["words"]:
                        for token in words(word["word"].replace("’", "'")):
                            label = vocabulary(token)
                            if label:
                                tracks.append([round(1000*word["start"]), round(1000*word["end"]), label])
                result[key] = tracks
    assert len(result) == 16
    assert sum(p[2]=="exact" for spans in result.values() for p in spans) == 22
    return result


def align_hypothesis(result, offset):
    tokens = [t for sentence in result.sentences for t in sentence.tokens]
    parts = [t.text.lower().replace("’", "'") for t in tokens]
    owner = [i for i, chunk in enumerate(parts) for _ in chunk]
    spans = []
    for m in TOKEN.finditer("".join(parts)):
        label = vocabulary(m.group())
        if not label:
            continue
        x, y = tokens[owner[m.start()]], tokens[owner[m.end()-1]]
        spans.append([round(1000*x.start)+offset, round(1000*(y.start+y.duration))+offset, label])
    return spans


def classify(bounds, tokens):
    a,b = bounds
    labels = {k for x,y,k in tokens if x <= b+PROXIMITY and y >= a-PROXIMITY}
    return "exact" if "exact" in labels else "related" if "related" in labels else "neither"


def extract(row, t):
    start = max(0, min(t-2300, row["samples"]//16-CROP_MS))
    with wave.open(row["path"], "rb") as w:
        assert (w.getframerate(), w.getnframes()) == (16000, row["samples"])
        w.setpos(start*16)
        x = np.frombuffer(w.readframes(CROP_MS*16), "<i2")
        assert len(x) == CROP_MS*16
    return x.astype(np.float32)/32768, start


def recognize(items, lookup, tags):
    import mlx.core as mx
    from mlx_audio.stt import load_model
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

    pending = sorted(items - set(tags))
    if not pending:
        return
    mx.set_cache_limit(180*2**20)
    model = load_model(str((ASSETS/MODELS["asr"]).resolve()))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    enable_equal_length_batches(model)
    for i in range(0, len(pending), 4):
        keys = pending[i:i+4]
        signals, starts = zip(*(extract(lookup[k.split("/")[0]], int(k.split("/")[1])) for k in keys))
        features = [log_mel_spectrogram(mx.array(x,dtype=mx.float16),model.preprocessor_config)
                    for x in signals]
        results = model.decode(mx.concatenate(features,axis=0))
        for key, offset, result in zip(keys, starts, results, strict=True):
            tags[key] = align_hypothesis(result, offset)
        time.sleep(.2)
    print("Independent checks",len(pending))


def extra_ranges(method, ms, lookup):
    meta = read(GRADES/f"{method}-long.json")[str(ms)]["app"]
    file = GRADES/meta["file"]
    assert digest(file)==meta["sha"]
    records = read(file)["clips"]
    spans = []
    by_file = []
    for r in records:
        row = lookup[r["id"]]
        t = trace(row, method, 0)
        staged = method in ("staged", "acoustic")
        hop = 80 if staged or method=="direct" else 20
        key = method if staged else str(ms)
        alerts = {(e["label"],e["time"]):e for e in t["events"][key]}
        if staged:
            extension = 240
        elif method == "rapid":
            extension = EXT[ms]
        else:
            extension = t["extensions"][key]
        for label, tick in r["extra"]:
            alert = alerts[label,tick]
            bounds = span(alert,ms,extension,"app",staged,row["samples"]/16,hop)
            assert any(a<=bounds[0]<bounds[1]<=b for a,b in r["cuts"])
            spans.append(dict(key=f"{r['id']}/{tick}", bounds=bounds))
        by_file.append(len(r["extra"]))
    assert len(spans)==meta["stats"]["extra"]
    return spans, by_file


def main(methods):
    lookup = {r["id"]:r for r in read(INDEX)["rows"]}
    pairs = [(m,ms) for m in methods for ms in ((500,) if m=="direct" else BUDGETS)]
    clips = {f"{m}-{ms}": extra_ranges(m,ms,lookup) for m,ms in pairs}
    provider = aligned_provider()
    path = FRESH/"asr-spot-check.json"
    pin = dict(index=digest(INDEX), model=MODELS["asr"], source=digest(Path(__file__)))
    previous = read(path) if path.exists() else dict(pin=pin, tags={})
    assert previous["pin"] == pin
    tags = previous["tags"]
    recognize({s["key"] for g,_ in clips.values() for s in g}, lookup, tags)
    write(path, previous)
    output = {}
    for setting, (rows, files) in clips.items():
        counts = Counter()
        for r in rows:
            p = classify(r["bounds"], provider[r["key"].split("/")[0]])
            q = classify(r["bounds"], tags[r["key"]])
            counts[p+"-"+q] += 1
        output[setting] = dict(n=len(rows), noMatch=counts["neither-neither"], votes=counts,
                               noInterruptions=files.count(0), maximum=max(files))
        print(setting, output[setting])
    write(FRESH/"alert-ambiguity.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("methods",nargs="+",choices=("direct","rapid","staged","student","acoustic"))
    main(**vars(p.parse_args()))
