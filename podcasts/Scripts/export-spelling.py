"""Export aggregate spelling diagnostics and one bundled demo interval to the private dashboard."""
import json
from pathlib import Path
import re
import sys

POC = Path(__file__).resolve().parents[2]
folder = POC / "artifacts/podcasts/checks"
evidence = json.loads((folder / "staged-no-text.json").read_text())
data = evidence["study"]
assert data["500"]["latencyMS"] == [588.84, 831.97, 1550.27]
assert [x["ms"] for x in evidence["mix"] if x["route"] == "spelling"] == [42740, 47220]
labels = json.loads((POC / "podcasts/Tests/PodcastMix.labels.json").read_text())
words = [(round(e["start"]*1000), round(e["end"]*1000)) for c in labels for e in c["events"]]
assert words[-2] == (46470, 46950)
assert [46720, 47460] in json.loads((folder / "first-build6.json").read_text())["streams"]["staged-500"]["replacements"]
summary = {}
for ms, rec in data.items():
    sound = rec["staged"]
    both = rec["stagedtext"]
    assert sound["n"] == both["n"] == 938
    assert (sound["matched"], both["matched"]) == (788, 877)
    assert (sound["ordinary"], both["ordinary"], sound["confusable"], both["confusable"]) == (25,26,13,13)
    assert rec["extraMatches"] == 89
    assert rec["additionalOnTime"] + rec["partial"] + rec["tooLate"] == 89
    summary[ms] = dict(sound=sound["accepted"], both=both["accepted"],
                       timely=rec["additionalOnTime"], partial=rec["partial"], late=rec["tooLate"],
                       outside=round((both["extraMS"]-sound["extraMS"])/1000, 1))
assert summary["500"] == dict(sound=741, both=741, timely=0, partial=45, late=44, outside=53.7)
line = "const spellingStudy=" + json.dumps(summary, separators=(",", ":")) + ";"
dashboard = POC / "scripts/nv_dashboard.html"
original = dashboard.read_text()
updated, count = re.subn(r"^const spellingStudy=.*;$", lambda _: line, original, flags=re.MULTILINE)
assert count == 1
# The route breakdown comes from the independent prefix replay. Keep it
# separate from the comparison that removes only the transcript.
if (folder / "staged-summary.json").exists():
    traced = json.loads((folder / "staged-summary.json").read_text())["study"]
    for ms in ("100", "250", "500"):
        assert traced[ms]["stagedtext"] == data[ms]["stagedtext"]
        routes = traced[ms]["acceptedByRoute"]
        assert (routes["direct"] + routes.get("recheck", 0) == summary[ms]["both"]
                and routes.get("spelling", 0) == 0)
    counts = traced["500"]["acceptedByRoute"]
    line = (f'<p id="stageSplit">Sound alone was enough for all 741. The current sound pattern '
            f'was strong enough for {counts["direct"]}. Another {counts["recheck"]} needed the second '
            'sound check. Spelling identified 89 more targets, all too late to meet this deadline.</p>')
    updated, count = re.subn(r'<p id="stageSplit">.*?</p>', lambda _: line, updated)
    assert count == 1
if "--check" in sys.argv:
    assert original == updated
elif original != updated:
    dashboard.write_text(updated)
