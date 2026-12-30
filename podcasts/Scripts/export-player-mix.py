"""Publish only the four complete foreground measurements from the first build 6 run.

The subsequent detector-switching trial was interrupted. Do not use the
sample table as a result for switching or as the research accuracy study.
"""
import json
from pathlib import Path
import re
import sys

POC = Path(__file__).resolve().parents[2]
CHECK = POC / "artifacts/podcasts/checks/first-build6.json"
guide = POC / "scripts/nv_dashboard.html"
report = json.loads(CHECK.read_text())
assert report["version"] == "0.5.0"
labels = json.loads((POC / "podcasts/Tests/PodcastMix.labels.json").read_text())
words = [(round(e["start"] * 1000), round(e["end"] * 1000))
         for clip in labels for e in clip["events"]]
assert len(words) == 8
rows = []
for key in ("staged-500", "tuned-500", "tuned-250", "tuned-100"):
    sample = report["streams"][key]
    seg, = sample["segments"]
    assert sample["rate"] == 16000 and sample["frames"] == seg["frames"] == 815520
    assert seg["firstFrame"] == 0 and sample["seconds"] == 50.97
    assert seg["engine"] == ("Nemotron" if key.startswith("staged-") else "Tuned 20 ms")
    assert seg["lookaheadMS"] == int(key.split("-")[1])
    cuts = sample["replacements"]
    assert all(0 <= lo < hi <= 50970 for lo, hi in cuts)
    assert all(a[1] < b[0] for a, b in zip(cuts, cuts[1:]))
    full = sum(any(lo <= a and b <= hi for lo, hi in cuts) for a, b in words)
    extra = sum(not any(lo < b and hi > a for a, b in words) for lo, hi in cuts)
    muted = sum(hi-lo for lo, hi in cuts) / 1000
    speed = sample["seconds"] / sample["elapsed"]
    name = seg["engine"]
    ms = seg["lookaheadMS"]
    rows.append(f'     <tr><th scope="row">{name}<span><i> · </i>{ms} ms</span></th>'
                f'<td>{full}/8</td><td>{extra}</td><td>{muted:.2f} s</td><td>{speed:.1f}×</td></tr>')
text = guide.read_text()
for key in ("staged-500", "tuned-500"):
    elapsed = report["streams"][key]["elapsed"]
    assert f"<strong>{elapsed:.1f} seconds</strong>" in text
table = '<tbody id="deviceMix">\n' + "\n".join(rows) + '\n    </tbody>'
updated, count = re.subn(r'<tbody id="deviceMix">.*?</tbody>', table, text, flags=re.S)
assert count == 1
if "--check" in sys.argv:
    assert text == updated
elif text != updated:
    guide.write_text(updated)
