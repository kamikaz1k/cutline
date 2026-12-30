"""Check the saved decisions with the existing Swift lab renderer in a private fixture.

The two fields of LabRecord have fixed names. Use its second input slot for the
Earlybird trace in a disposable directory. Never update the bundled comparison.
"""

import argparse
import json
import runpy
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/podcasts/paired"
DEFAULT = ROOT / "artifacts/podcasts/earlybird/test-earlybird.json"


def main(path):
    scorer = runpy.run_path(str(Path(__file__).with_name("score-comparison.py")))
    report = json.loads(path.with_suffix(".report.json").read_bytes())
    ref = json.loads((BASE / "test-reference.json").read_bytes())
    nemo = json.loads((BASE / "test-nemotron.json").read_bytes())
    eb = json.loads(path.read_bytes())
    assert eb["pcmSha256"] == report["pcmSha256"] == ref["pcmSha256"]
    eb["volatile"] = sum(not a["final"] for a in eb["alerts"])
    expected = {}
    for delay in (100, 250, 500):
        methods = report["budgets"][str(delay)]["methods"]
        expected[delay] = {
            "nemotron": methods["nemotron"]["player"],
            "apple": methods["earlybird"]["player"],
        }
    traces = {"nemotron": nemo, "apple": eb}
    for lead in (None, 1500):
        data = {k: scorer["score"](ref, v["alerts"], 3000, lead) for k, v in traces.items()}
        if lead is None:
            expected[3000] = data
        else:
            expected[3000]["shorter"] = data
    with tempfile.TemporaryDirectory(prefix="cutline-replay-") as tmp:
        inputs = Path(tmp) / "podcasts/App/Resources"
        target = Path(tmp) / "artifacts/podcasts/paired"
        inputs.mkdir(parents=True)
        target.mkdir(parents=True)
        (inputs / "ComparisonTest.wav").symlink_to(BASE / "test.wav")
        (inputs / "ComparisonTest.json").write_text(json.dumps({**ref, **traces}))
        (target / "test-report.json").write_text(json.dumps(expected))
        subprocess.run([BASE / "PairChecks", "test"], check=True, cwd=tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?", type=Path, default=DEFAULT)
    main(ap.parse_args().trace)
