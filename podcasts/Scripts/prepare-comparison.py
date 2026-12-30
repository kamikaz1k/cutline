"""Rebuild the frozen test stream and evaluation-only annotations from local data."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/podcasts/paired"
TESTS = ROOT / "podcasts/Tests"
RATE = 16_000


def pcm(path):
    with wave.open(str(path), "rb") as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, RATE)
        return f.readframes(f.getnframes())


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    source = ROOT / "artifacts/detection/test.jsonl"
    anchors = json.loads((source.parent / "phone-anchors.json").read_bytes())
    assert anchors["source"] == sha(source.read_bytes())
    rows = [json.loads(line) for line in source.open()]
    marked = {r["id"]: m for r, m in zip((r for r in rows if r["times"]), anchors["timings"], strict=True)}
    index = {r["id"]: r for r in rows}
    with (ROOT / "artifacts/matchbox/public/naturalvoices/audio_license.csv").open() as fp:
        license_by_recording = {k.strip(): v.strip() for k, v in list(csv.reader(fp))[1:]}
    raw_root = (ROOT / "artifacts/matchbox/naturalvoices/raw").resolve()
    test = json.loads((TESTS / "Comparison.clips.json").read_bytes())
    mix = json.loads((TESTS / "PodcastMix.labels.json").read_bytes())
    demo = [{"clip": r["source"], "kind": index[r["source"]]["kind"],
             "a": round(r["start"]*1000), "b": round(r["end"]*1000),
             "events": [{"word": e["word"], "a": round(e["start"]*1000),
                         "b": round(e["end"]*1000)} for e in r["events"]]} for r in mix]
    def recordings(clips):
        return {index[x["clip"]]["recording"] for x in clips}
    assert len(recordings(test)) == 176 and not recordings(test) & recordings(demo)
    assert Counter(x["kind"] for x in test) == {"target": 116, "ordinary": 60, "confusable": 60}
    assert len({index[c["clip"]]["sha256"] for c in test+demo}) == len(test+demo)
    for name, clips in [("test", test), ("mix", demo)]:
        data = bytearray()
        for clip in clips:
            row = index[clip["clip"]]
            assert row["split"] == "test" and row["kind"] == clip["kind"]
            assert license_by_recording[row["recording"]] == "cc-by"
            path = (ROOT / row["path"]).resolve()
            assert path.is_relative_to(raw_root)
            raw = pcm(path)
            assert sha(raw) == row["sha256"] and len(raw) == row["samples"]*2
            if name == "test":
                data.extend(bytes(3200))
                assert round(len(data)/32) == clip["a"]
                data.extend(raw)
                assert round(len(data)/32) == clip["b"]
                data.extend(bytes(3200))
            # Both timestamps and phones stay out of the detector inputs.
            for word, label, times, event, (first, context) in zip(
                    row["words"], row["labels"], row["times"], clip["events"], marked.get(row["id"], []), strict=True):
                a, b = times
                assert (event["word"], event["a"], event["b"]) == (word, clip["a"]+a, clip["a"]+b)
                event["label"] = label
                if first is not None:
                    assert a < first < b
                    event["first"] = clip["a"]+first
                    event["agreement"] = bool(context and abs(context[0]-a) <= 80 and abs(context[2]-b) <= 80
                                              and abs(context[1]-first) <= 40 and a < context[1] < b)
        if name == "test":
            with wave.open(str(OUT / "test.wav"), "wb") as sink:
                sink.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                sink.writeframes(data)
        else:
            data = pcm(ROOT / "podcasts/App/Resources/PodcastMix.wav")
        obj = dict(clips=clips, samples=len(data)//2, pcmSha256=sha(data))
        (OUT / f"{name}-reference.json").write_text(json.dumps(obj, indent=2)+"\n")
        print(name, len(clips), len(data)/32000, sha(data))


if __name__ == "__main__":
    prepare()
