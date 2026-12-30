"""Compare the phone's predicted regions with local reference labels."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
report = json.loads(Path(sys.argv[1]).read_text())
if "error" in report:
    raise SystemExit(report["error"])
for name, labels, duration in [
    ("PodcastMix","podcasts/Tests/PodcastMix.labels.json",50.97),
    ("Example","apple/Assets/Example.json",23.555),
]:
    r = report[name]
    if abs(r["seconds"]-duration) > .001 or r["peakBlocks"] > 15:
        raise SystemExit("Audio duration or queue bound check failed.")
    targets = [w for s in json.loads((root/labels).read_text()) for w in s["events"]]
    masks = r["replacementMS"]
    hits = set()
    full = partial = 0
    for w in targets:
        start, end = round(w["start"]*1000), round(w["end"]*1000)
        overlap = [(i,a,b) for i,(a,b) in enumerate(masks) if a < end and b > start]
        hits.update(i for i,_,_ in overlap)
        if any(a <= start and b >= end for i,a,b in overlap): full += 1
        elif overlap: partial += 1
    print(name,r["engine"],f"{full}/{len(targets)} fully covered,",partial,"partial,",
          len(targets)-full-partial,"missed,",len(masks)-len(hits),"extra cuts,",
          f'{r["firstBlock"]:.3f}s to first block, {r["seconds"]/r["elapsed"]:.1f}x real time')
