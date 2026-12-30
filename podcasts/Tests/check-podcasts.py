"""Score continuous playback on independent human clips. Uses the local corpus only."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import subprocess
import tempfile
import wave

root = Path(__file__).resolve().parents[2]
corpus = root / "artifacts/matchbox"
checks = root / "artifacts/podcasts/checks"
parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=("dev","test"), default="test")
parser.add_argument("--engine", choices=("speech","compact","both"), default="both")
args = parser.parse_args()
manifest = corpus / "podcast" / args.split / "index.jsonl"
rng = random.Random(1342608)
demo = {s["source"].rsplit("_",1)[0] for s in json.loads((root/"podcasts/Tests/PodcastMix.labels.json").read_text())}
with (corpus/"public/naturalvoices/audio_license.csv").open() as f:
    tags = {k.strip():v.strip() for k,v in list(csv.reader(f))[1:]}
rows = [r for line in manifest.open() if (r:=json.loads(line))["agreement"] and r["split"] == args.split
        and r["recording"] not in demo and tags.get(r["recording"]) == "cc-by"]
rng.shuffle(rows)
# Stratify by label and cap repeated sources. No recognized words or scores are
# used in the selection. This is a stress test, not natural speech prevalence.
selected = []
used = Counter()
for kind, n in (("asshole",10),("bitch",20),("damn",20),("shit",25),("fucking",25),("fuck",20),
                ("ordinary",60),("confusable",60)):
    matches = [r for r in rows if
               (len(r["events"])==1 and r["events"][0]["word"] == kind) or
               (not r["events"] and r["kind"] == kind)]
    take = 0
    for row in sorted(matches,key=lambda r:used[r["recording"]]):
        if take == n: break
        if used[row["recording"]] >= 4: continue
        selected.append(row)
        used[row["recording"]] += 1
        take += 1
rng.shuffle(selected)
rate = 16000
print(args.split, "sources",len(used),"clips",len(selected), Counter(r["kind"] for r in selected),flush=True)
assert not set(used).intersection(demo)
assert len({r["sha256"] for r in selected}) == len(selected)
records = []


def render(path):
    with wave.open(str(path),"wb") as out:
        out.setparams((1,2,rate,0,"NONE","not compressed"))
        for r in selected:
            src = (manifest.parent / r["audio"]).resolve()
            assert src.is_relative_to((corpus/"naturalvoices/raw").resolve())
            with wave.open(str(src),"rb") as audio:
                assert (audio.getsampwidth(),audio.getnchannels(),audio.getframerate()) == (2,1,rate)
                data = audio.readframes(audio.getnframes())
            assert hashlib.sha256(data).hexdigest() == r["sha256"]
            out.writeframesraw(bytes(3200))
            start = out.getnframes() / rate
            out.writeframesraw(data)
            end = out.getnframes() / rate
            events = [dict(word=w["word"], a=round((start+w["start"])*1000),
                           b=round((start+w["end"])*1000)) for w in r["events"]]
            records.append(dict(clip=src.stem,kind=r["kind"],a=round(start*1000),b=round(end*1000),events=events))
            out.writeframesraw(bytes(3200))
    (checks/f"human-{args.split}.json").write_text(json.dumps(records,indent=2)+"\n")


def report(engine, result):
    cuts = result["edits"]
    counts, by_word, controls = Counter(), {}, {}
    hits = set()
    for r in records:
        if not r["events"]:
            d = controls.setdefault(r["kind"],Counter())
            d["clips"] += 1
            d["clean_ms"] += r["b"] - r["a"]
            d["clips_cut"] += int(any(a < r["b"] and b > r["a"] for a,b in cuts))
            d["ms_removed"] += sum(max(0,min(b,r["b"]) - max(a,r["a"])) for a,b in cuts)
        for w in r["events"]:
            overlaps = [(i,a,b) for i,(a,b) in enumerate(cuts) if a < w["b"] and b > w["a"]]
            hits.update(i for i,_,_ in overlaps)
            full = any(a <= w["a"] and b >= w["b"] for _,a,b in overlaps)
            kind = "full" if full else "partial" if overlaps else "missed"
            counts[kind] += 1
            by_word.setdefault(w["word"],Counter())[kind] += 1
    extras = [cut for i,cut in enumerate(cuts) if i not in hits]
    for name,d in controls.items():
        d["clips_with_unmatched_cut"] = sum(
            any(a < r["b"] and b > r["a"] for a,b in extras) for r in records if r["kind"] == name)
    summary = dict(engine=engine,split=args.split,sources=len(used),clips=len(records),
                   targets=sum(counts.values()),outcomes=dict(counts),by_word=by_word,
                   edited_ms=sum(b-a for a,b in cuts),target_ms=sum(w["b"]-w["a"] for r in records for w in r["events"]),
                   cuts=len(cuts),unmatched_cuts=len(cuts)-len(hits),controls=controls,
                   speed=round(result["seconds"]/result["compute"],2),
                   **{k:round(result[k],3) for k in ("first","seconds","compute")})
    print(json.dumps(summary,sort_keys=True),flush=True)
    (checks/f"human-{args.split}-{engine}-summary.json").write_text(json.dumps(summary,indent=2)+"\n")


with tempfile.TemporaryDirectory(dir=checks) as folder:
    audio = Path(folder)/"evaluation.wav"
    render(audio)
    for engine in (["speech","compact"] if args.engine == "both" else [args.engine]):
        dest = checks/f"human-{args.split}-{engine}.json"
        print(engine, flush=True)
        subprocess.run([checks/"analysis/EpisodeCheck","--measure",audio,dest,engine],
                       cwd=root,check=True,timeout=900)
        report(engine,json.loads(dest.read_text()))
