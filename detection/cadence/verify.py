"""Independently verify local training receipts, edits, locked settings and aggregate counts."""

import hashlib
import json
from collections import Counter

import numpy as np

from ..bird_edit import Editor
from ..earlybird_corpus import pcm
from ..nemotune.editor import HalfBlockEditor
from ..recovery.budget import archived
from ..recovery.grading import Corpus
from .artifacts import LOCK, NAMES, locked, weights, work
from .evaluate import EXPECTED, GRIDS, RESULT, artifact
from .paths import BUDGETS, OUT, ROOT, digest, read, write
from .policy import CAPS
from .predict import predictions
from .score import Playback


def receipts():
    path, worker = work()
    for name in NAMES:
        weights(name)
    epoch = worker["epochs"]
    assert len(epoch) == 12 and all(
        e["epoch"] == j and e["phase"] == 1 + int(j > 5) and e["loss"] > 0
        for j, e in enumerate(epoch, 1)
    )
    progress = [json.loads(v) for v in (path / "progress.jsonl").read_text().splitlines()]
    recs = [p for p in progress if "all_done" in p]
    assert all(r["all_done"] == r["all_total"] == worker["batches"] * 12 for r in recs[-1:])
    assert recs[0]["all_done"] == 1 and np.all(np.diff([x["all_done"] for x in recs]) > 0)
    assert progress[-1]["finished"] == worker
    for j, e in enumerate(epoch):
        m = [r for r in recs if r["all_done"] == (j + 1) * worker["batches"]]
        assert len(m) == 1 and m[0]["loss"] == e["loss"]
    assert (ROOT / "removed.json").is_file() and not (ROOT / "volume.json").exists()
    return {
        "worker": digest(path / "worker.json"),
        "updates": len(recs),
        "steps": recs[-1]["all_done"],
    }


def accounting(grid, ms, key, old, z):
    file = artifact(grid, ms, key)
    r = read(file)
    assert r["stats"] == z["stats"]
    s = r["stats"]
    for k in ("accepted", "open", "matched", "full", "usable", "pastMS", "audibleMS"):
        assert s[k] == sum(v[k] for v in r["words"])
    assert len(r["words"]) == s["n"] == 938
    assert all(
        w["accepted"] <= w["usable"] and w["full"] <= w["accepted"] <= w["matched"]
        for w in r["words"]
    )
    if "versus" in z:
        diff = z["versus"]["prior"]
        assert diff["netPass"] == s["accepted"] - old["accepted"]
        assert diff["netPass"] == diff["addedPass"] - diff["lostPass"]
        assert diff["win"] == (
            all(s[k] <= old[k] for k in ("ordinary", "confusable"))
            and s["accepted"] > old["accepted"]
        )
    return digest(file)


def verify_edits(d, service, ms, cfg, grid):
    """Apply every primary alert to the original bytes via the bounded PCM editor."""
    saved = read(artifact(grid, ms, "fast-primary"))
    out = Counter()
    for c in saved["clips"]:
        i = c["clip"]
        audio = np.rint(pcm(d.rows[i]) * 32768).astype("<i2")
        assert hashlib.sha256(audio).hexdigest() == d.rows[i]["sha256"]
        received = hashlib.sha256()
        editor = (HalfBlockEditor if grid == 10 else Editor)(received.update, ms, cfg["extension"])
        events = {e[1]: e for e in c["signals"]}
        assert len(events) == c["alerts"]
        raw = memoryview(audio).cast("B")
        first = d.off[i]
        for j in range(d.lens[i]):
            t = (j + 1) * 20
            editor.push(
                raw[640 * j : 640 * j + 640],
                t,
                events.get(t),
                d.m[first + j],
                round(service[first + j] * 1e6),
            )
        editor.finish()
        assert editor.sent == len(audio) and editor.peak_bytes <= (ms + 20) * 32
        for a, b in c["edits"]:
            audio[round(16 * a) : round(16 * b)] = 0
        assert received.digest() == hashlib.sha256(audio).digest(), (ms, grid, i)
        out.update(samples=len(audio), clips=1, alerts=len(events))
    assert out["alerts"] == sum(
        saved["stats"][k] for k in ("ordinary", "confusable", "positive", "untimed")
    )
    return dict(out)


def main():
    doc = read(RESULT)
    record = locked()
    assert digest(LOCK) == doc["lock"]
    checks = {"source": digest(RESULT), "training": receipts(), "scores": {}, "render": {}}
    assert record["trials"] == 2160 and len(record["settings"]) == 18
    for grid in GRIDS:
        for ms in BUDGETS:
            group = doc["results"][str(grid)][str(ms)]
            old = group["prior"]["stats"]
            assert (old["accepted"], old["ordinary"], old["confusable"]) == EXPECTED[grid][ms]
            for tier in CAPS[ms]:
                for kind in ("fast", "slow", "thin"):
                    tag = kind + "-" + tier
                    checks["scores"][f"{grid}-{ms}-{tag}"] = accounting(
                        grid, ms, tag, old, group[tag]
                    )
    base = Corpus("test")
    costs = np.full(4 * len(base.costs), 8.0)
    costs[::4] = archived(base) + 1.0
    for name in NAMES:
        todo = [
            c
            for c in record["settings"]
            if c["tier"] == "primary" and c["hop"] == 20 and c["name"] == name
        ]
        if not todo:
            continue
        d = Playback("test", predictions("test", name), 20)
        for cfg in todo:
            ms = cfg["ms"]
            for grid in GRIDS:
                result = verify_edits(d, costs, ms, cfg, grid)
                print(ms, grid, result, flush=True)
                checks["render"][f"{grid}-{ms}"] = result
        del d
    assert len(checks["scores"]) == 54 and len(checks["render"]) == 6
    write(OUT / "verified.json", checks)


if __name__ == "__main__":
    main()
