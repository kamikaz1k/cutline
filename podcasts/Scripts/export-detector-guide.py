"""Export only the aggregate results of the locked 10 ms edit-grid comparison."""
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

POC = Path(__file__).resolve().parents[2]
ROOT = POC / "artifacts/detection"
C20 = ROOT / "cadence20"
TARGET = POC / "podcasts/App/Resources/DetectorGuide.json"


def export():
    lock = hashlib.sha256((C20 / "selection.json").read_bytes()).hexdigest()
    assert lock == (C20 / "selection.sha256").read_text().strip()
    with (C20 / "results/aggregate.csv").open() as f:
        rows = {(int(v["delay_ms"]), v["role"]): v for v in csv.DictReader(f) if v["edit_ms"] == "10"}
    older = json.loads((ROOT / "nemotron-finetune/results/prior-grid.json").read_text())["results"]
    history = ["Adaptive Earlybird", "Earlier fine-tune", "Nemotron"]
    result = []
    for ms, reference in zip((100, 250, 500), history, strict=True):
        a = older[str(ms)]["nemotron"]
        b = rows[ms, "fast-primary"]
        prev = rows[ms, "prior"]
        assert a["n"] == int(b["targets"]) == int(prev["targets"]) == 938
        assert b["epoch"] == "8" and b["within_all_three"] == "1"
        staged = dict(hits=a["accepted"], full=a["full"], open=a["open"],
                      ordinary=a["ordinary"], similar=a["confusable"])
        tuned = dict(hits=int(b["on_time"]), full=int(b["whole_word"]), open=int(b["fully_audible"]),
                     ordinary=int(b["ordinary_fp"]), similar=int(b["soundalike_fp"]))
        result.append(dict(ms=ms, staged=staged, tuned=tuned, prior=reference, priorHits=int(prev["on_time"])))
    assert [v["staged"]["hits"] for v in result] == [10, 412, 741]
    assert [v["tuned"]["hits"] for v in result] == [156, 602, 700]
    return json.dumps(dict(n=938, selection=lock, rows=result), indent=2) + "\n"


if __name__ == "__main__":
    text = export()
    dashboard = POC / "scripts/nv_dashboard.html"
    html = dashboard.read_text()
    line = "const phoneStudy=" + json.dumps(json.loads(text), separators=(",", ":")) + ";"
    updated, count = re.subn(r"^const phoneStudy=.*;$", lambda _: line, html, flags=re.MULTILINE)
    assert count == 1
    if "--check" in sys.argv:
        assert TARGET.read_text() == text and updated == html
    else:
        TARGET.write_text(text)
        if html != updated:
            dashboard.write_text(updated)
