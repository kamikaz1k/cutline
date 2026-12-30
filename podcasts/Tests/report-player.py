"""Check the completed output on the Mac. Labels never inform the detector."""
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
if report.get("error"):
    raise SystemExit("Player check failed. " + report["error"])
labels = json.loads(Path(__file__).with_name("PodcastMix.labels.json").read_text())
events = [(round(w["start"]*1000),round(w["end"]*1000)) for clip in labels for w in clip["events"]]
print("Cutline Pods",report["version"])
models = {"apple":("Apple Speech",2000),"nemotron":("Nemotron",2000)}
updated = "tuned-250" in report["streams"]
if updated:
    models["staged-500"] = ("Nemotron",500)
    models.update({f"tuned-{ms}":("Tuned 20 ms",ms) for ms in (100,250,500)})
assert set(report["streams"]) == set(models) | {"switches"}
for name, stream in sorted(report["streams"].items()):
    assert stream["frames"] == 815520 and stream["rate"] == 16000
    assert stream["peakBlocks"] <= 25
    frames = 0
    for part in stream["segments"]:
        assert part["firstFrame"] == frames
        frames += part["frames"]
    assert frames == stream["frames"]
    if name == "switches":
        assert {(p["engine"], p["lookaheadMS"]) for p in stream["segments"]} == {
            (engine, ms) for engine in ("Apple Speech", "Nemotron") for ms in (100,250,500,2000,3000)
        }
    else:
        assert len(stream["segments"]) == 1
        part = stream["segments"][0]
        assert (part["engine"],part["lookaheadMS"]) == models[name]
        if name.startswith("tuned-"):
            assert 0 < part["startup"] < part["elapsed"] < stream["seconds"]
            print(name, f'first block {part["startup"]:.2f}s')
    masks = stream["replacements"]
    assert all(0 <= start < end <= 50970 for start,end in masks)
    if name.startswith("tuned-"):
        assert len(masks) > 0
    full = sum(any(start <= a and b <= end for start,end in masks) for a,b in events)
    extra = sum(not any(start < b and a < end for a,b in events) for start,end in masks)
    total = sum(b-a for a,b in masks)/1000
    print(name,stream["frames"],"frames,",f'{stream["seconds"]/stream["elapsed"]:.2f}x real time,',
          f'{full}/{len(events)} full, {extra} unmatched cuts, {total:.2f} seconds muted.')
marks = report["transport"]
transport = {s["action"]:(s["detector"],s["lookaheadMS"]) for s in marks}
restored = "restore detector lookahead" if "restore detector lookahead" in transport else "restore long lookahead"
if restored == "restore detector lookahead":
    for action in ("live detector",restored,"restore policy"):
        assert transport[action] == ("Nemotron",500)
    assert transport["tuned detector"] == ("Tuned 20 ms",250)
    assert transport["tuned background"] == ("Apple Speech",2000)
    assert transport["tuned restore"] == ("Tuned 20 ms",500)
    for action in ("paused change","background policy","end change","finished"):
        assert transport[action] == ("Apple Speech",100)
changes = ["tuned detector",restored,"tuned fast","tuned long","tuned background","tuned restore"] if updated else []
# Retained build 5/6 reports started on Apple Speech. Build 7 adds a
# separate switch to Apple after confirming the unmodified podcast preset.
initial = ["start"]
if len(marks) > 1 and marks[1]["action"] == "apple long":
    assert (marks[0]["detector"],marks[0]["lookaheadMS"]) == ("Nemotron",500)
    assert (marks[1]["detector"],marks[1]["lookaheadMS"]) == ("Apple Speech",2000)
    initial.append("apple long")
assert [s["action"] for s in marks] == [*initial,"live detector",*changes,"live lookahead","paused change",
        "seek","rapid changes","background policy","restore policy","end seek","end change","finished"]
assert abs(marks[-1]["position"]-50.97) < .002
for step in marks:
    print(f'{step["action"]} at {step["position"]:.2f} s · {step["detector"]} {step["lookaheadMS"]} ms · {step["seconds"]:.2f} s')
print("Full player checks passed.")
