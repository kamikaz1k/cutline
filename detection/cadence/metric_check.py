"""Compare the standalone public metric to every primary test word and control."""

from collections import Counter
from pathlib import Path

from ..bird_end import active_trace, endpoint
from ..recovery.budget import archived
from ..recovery.grading import Corpus
from .artifacts import LOCK, locked
from .evaluate import GRIDS, RESULT, artifact
from .metric import Alert, Word, score
from .paths import BUDGETS, OUT, digest, read, write
from .predict import predictions
from .score import Playback, scenario


def check():
    lock = locked()
    doc = read(RESULT)
    assert digest(LOCK) == doc["lock"]
    cfg = {q["ms"]: q for q in lock["settings"] if q["hop"] == 20 and q["tier"] == "primary"}
    (model,) = {q["name"] for q in cfg.values()}
    d = Playback("test", predictions("test", model), 20)
    base = Corpus("test")
    wait = scenario(base.lens, archived(base) + 1.0)
    assert len(wait) == len(d.m)
    result = {}
    for ms in BUDGETS:
        ext = cfg[ms]["extension"]
        for grid in GRIDS:
            path = artifact(grid, ms, "fast-primary")
            rec = read(path)
            words = {(w["clip"], w["index"]): w for w in rec["words"]}
            signals = {c["clip"]: c["signals"] for c in rec["clips"]}
            counts = Counter()
            for i, clip in enumerate(d.rows):
                t = [Word(str(c), a, b, p) for c, a, b, p in d.words.get(i, [])]
                if clip["kind"] == "target" and not t:
                    counts["excluded"] += 1
                    continue
                part = slice(d.off[i], d.off[i] + d.lens[i])
                notes = signals.get(i, [])
                trail = active_trace(notes, d.m[part], hop=20, waits=wait[part])
                alerts = []
                for c, clock in notes:
                    proc = wait[part][clock // 20 - 1]
                    end = min(clip["samples"] / 16, endpoint(clock, ms, proc, trail[clock], ext))
                    alerts.append(Alert(str(c), clock, float(proc), float(end)))
                v = score(t, alerts, ms, grid)
                for j, hit in enumerate(v["words"]):
                    truth = words[i, j]
                    for k, label in (
                        ("on_time", "accepted"),
                        ("whole", "full"),
                        ("fully_audible", "open"),
                        ("matched", "matched"),
                    ):
                        assert int(hit[k]) == truth[label], (i, j, ms, grid, k)
                        counts[label] += int(hit[k])
                    counts["n"] += 1
                counts["unmatched" if t else clip["kind"]] += v["unmatched_alerts"]
            assert counts.pop("excluded") == 13
            assert counts["n"] == 938 and len(counts) == 8
            assert all(rec["stats"][k] == v for k, v in counts.items())
            result[f"{grid}-{ms}"] = dict(counts)
            print(grid, ms, dict(counts))
    write(
        OUT / "metric.json",
        {
            "source": digest(RESULT),
            "metric": digest(Path(__file__).with_name("metric.py")),
            "results": result,
        },
    )


if __name__ == "__main__":
    check()
