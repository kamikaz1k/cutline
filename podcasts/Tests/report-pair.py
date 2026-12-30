"""Re-score the physical device's alert times and check the phone's masks."""
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
scorer = runpy.run_path(str(ROOT/"podcasts/Scripts/score-comparison.py"))
data = json.loads(Path(sys.argv[1]).read_bytes())
if "error" in data:
    raise SystemExit(data["error"])
name = "test" if "--full" in sys.argv else "mix"
out = ROOT/"artifacts/podcasts/paired/phone"
out.mkdir(exist_ok=True, parents=True)
for key in scorer["ENGINES"]:
    record = dict(data[key], pcmSha256=data["pcmSha256"], os=data["system"])
    (out/f"{name}-{key}.json").write_text(json.dumps(record,indent=2)+"\n")
    print(key,"alerts",len(record["alerts"]),"feed p99",round(record["feedP99MS"],1),"max",round(record["feedMaxMS"],1))
results = scorer["compare"](name,directory=out)
for key in scorer["ENGINES"]:
    assert data["removedMS"][key] == [v[key]["editedMS"] for v in results.values()]
print("Paired phone timing and mask lengths verified.",data["system"])
