"""Check the 10 ms hypothesis against every historical classifier and layer probe."""

from ..recovery.budget import RESULTS, archived, playback
from ..recovery.evaluate import SUMMARY, details
from ..recovery.grading import Corpus, adaptive, pending
from ..recovery.live import charge
from ..recovery.probe_eval import LOCK as PL
from ..recovery.probe_eval import NAMES, locked, scores
from .evaluate import REPORT, SUMMARY_FILE
from .policy import REFERENCES
from .precision import PRECISION, check_grids
from .shared import BASE, BUDGETS, digest, read, write


def main():
    prior = read(SUMMARY)
    now = read(SUMMARY_FILE)
    grid = read(PRECISION)
    assert now["prior"] == digest(SUMMARY) and grid["source"] == digest(SUMMARY_FILE)
    d = Corpus("test")
    out = {ms: {} for ms in BUDGETS}
    for ms in BUDGETS:
        k = str(ms)
        for name, row in prior["results"][k].items():
            ext = adaptive(ms)["extension"]
            if name == "adaptive":
                times = d.waits
            elif name == "nemotron":
                ext = 240
                times = d.nemo_times
            else:
                times = charge(d, row["setting"]["net"])
            old = details(name, ms)
            assert row["stats"] == old["stats"]
            stats = check_grids(d, old, ms, ext, times)["stats"]
            out[ms][name] = stats
        assert len(out[ms]) == 18
        assert out[ms][REFERENCES[ms]] == grid["results"][k]["prior"]
        print("Previous methods checked", ms, len(out[ms]), flush=True)
    probes = read(RESULTS)
    assert probes["probes"] == digest(PL) and probes["test"] == digest(
        BASE / "test" / "receipt.json"
    )
    settings = locked()["selected"]
    fp = archived(d)
    costs = {"large": fp + 1.0, "early": d.costs + 1.0, "serial": fp + d.costs + 1.0}
    waits = {k: pending(v, d.lens) for k, v in costs.items()}
    for name in NAMES:
        y = scores("test", name)
        for ms in BUDGETS:
            k = str(ms)
            before = probes["results"][k][name]
            times = waits[before["path"]]
            old, rec = playback(d, y, settings[name][k], ms, times)
            assert all(v == before[q] for q, v in rec.items())
            out[ms]["probe-" + name] = check_grids(d, old, ms, 240, times)["stats"]
        print("Probe", name, flush=True)
    for ms in BUDGETS:
        g = out[ms]
        assert len(g) == 25
        a = g["adaptive"]
        candidates = sorted(
            [
                (v["accepted"], key, v["ordinary"], v["confusable"])
                for key, v in g.items()
                if v["ordinary"] <= a["ordinary"] and v["confusable"] <= a["confusable"]
            ],
            reverse=True,
        )
        print(ms, candidates[:4], flush=True)
    write(REPORT / "prior-grid.json", {"inputs": digest(PRECISION), "results": out})


if __name__ == "__main__":
    main()
