"""250 ms stress test. Apply the same service times to each locked set of decisions."""

from collections import defaultdict

import numpy as np

from ..recovery.evaluate import details, resample, same_words
from ..recovery.grading import adaptive, pending
from ..recovery.observations import clocks, inputs, metadata
from .artifacts import LOCK, locked
from .evaluate import REPORT, SUMMARY_FILE
from .policy import REFERENCES
from .predict import predictions
from .shared import BASE, digest, read, write
from .stream import DEST, sources

TIMING = REPORT / "timing-250.json"


def coverage(words, active, waits, delay, grid, padding):
    """Sum the on-time probabilities over matched words for all contiguous six-tick windows.

    waits includes the service for the alert plus the five possible continuations.
    Each possible placement of the alert in this trace has equal weight. Endpoints
    are all multiples of 20, so the two grids have identical extension eligibility.
    """
    assert grid in (10, 20) and waits.shape[1] == 6 and padding % 20 == 0
    assert len(waits) and np.isfinite(waits).all() and waits.min() >= 0
    count = 0
    for w, pulses in zip(words, active, strict=True):
        t = w["t"]
        if t is None:
            continue
        # Rounding the deadline down is equivalent to rounding the start up.
        slack = (w["p"] // grid) * grid + delay - 20 - t
        ok = waits[:, 0] <= slack
        if w["b"] > t + 240 and ok.any():
            end = np.full(len(waits), t + 240)
            live = ok.copy()
            for i, pulse in enumerate(pulses, 1):
                tick = t + 80 * i
                live &= tick + waits[:, i] + 20 - delay <= end
                if pulse:
                    end[live] = np.maximum(end[live], tick + padding)
            ok &= end >= w["b"]
        count += int(ok.sum())
    return count / len(waits)


def pulses(words, logits, off, lens, threshold):
    out = []
    for w in words:
        i, t, c = w["clip"], w["t"], w["label"]
        if t is None:
            out.append(())
            continue
        j = (t - 20) // 80
        assert 0 <= j < lens[i] and 20 + j * 80 == t and c > 0
        block = logits[off[i] : off[i] + lens[i]]
        out.append(tuple(block[j + 1 : j + 6, 5, c - 1] >= threshold))
    return out


def whole_words(rows, before, after):
    """Paired listener diagnostic on the original 20 ms grid."""
    groups = defaultdict(lambda: np.zeros(3))
    won = lost = 0
    for a, b in same_words(before, after):
        row = rows[a["clip"]]
        assert row["group_known"]
        change = b["full"] - a["full"]
        won += int(change > 0)
        lost += int(change < 0)
        groups[row["speaker"]] += [1, 100 * change, 100 * (b["accepted"] - a["accepted"])]
    assert won - lost == after["stats"]["full"] - before["stats"]["full"]
    return {"gained": won, "lost": lost, **resample(groups, ["fullPP", "passPP"], 145139)}


def main():
    locked()
    summary = read(SUMMARY_FILE)
    stamp = DEST / "test-tuned8.json"
    trace = stamp.with_suffix(".npz")
    info = read(stamp)
    live = read(DEST / "test-scores.json")
    assert summary["lock"] == live["lock"] == digest(LOCK)
    assert info["stamp"]["files"] == sources() and info["trace"] == digest(trace)
    assert live["processing"]["tuned8"]["evidence"] == digest(stamp)
    with np.load(trace, allow_pickle=False) as f:
        costs = f["times"]
    queued = pending(costs, [len(costs)])
    windows = {
        "fixed8": np.full((1, 6), 8.0),
        "fixed13": np.full((1, 6), 13.0),
        "fixed21": np.full((1, 6), 21.0),
        "serviceOnly": np.lib.stride_tricks.sliding_window_view(costs, 6),
        "withQueue": np.lib.stride_tricks.sliding_window_view(queued, 6),
    }
    out = {
        "source": digest(SUMMARY_FILE),
        "evidence": digest(stamp),
        "windows": len(windows["withQueue"]),
        "queueLe10": float((queued <= 10).mean()),
        "queueLe20": float((queued <= 20).mean()),
        "results": {},
    }
    rows = inputs("test")
    lens, off = clocks(rows)
    p = BASE / "test"
    receipt = read(p / "receipt.json")
    assert receipt["source"] == metadata("test", rows)
    assert digest(p / "m.npy") == receipt["files"]["m"]
    old = np.load(p / "m.npy", mmap_mode="r", allow_pickle=False)
    new = predictions("test", "tuned8")
    prior = REFERENCES[250]
    reference = details(prior, 250)
    for name in ("prior", "tuned-primary", "tuned-matched"):
        if name == "prior":
            record = reference
            assert record["stats"] == summary["baselines"]["250"][prior]
            common = summary["common"]["250"][prior]
            logits = old
            ext = adaptive(250)["extension"]
        else:
            rec = summary["results"]["250"][name]
            assert rec["setting"]["name"] == "tuned8"
            record = read(REPORT / f"{name}-250.json")
            assert record["stats"] == rec["stats"]
            common = rec["common"]
            logits = new
            ext = rec["setting"]["extension"]
            if name == "tuned-matched":
                out["fullWords"] = whole_words(rows, reference, record)
        words = record["words"]
        assert len(words) == 938 and sum(w["t"] is not None for w in words) == common["matched"]
        active = pulses(words, logits, off, lens, ext["threshold"])
        result = {
            grid: {
                tag: coverage(words, active, times, 250, grid, ext["padding"])
                for tag, times in windows.items()
            }
            for grid in (20, 10)
        }
        assert result[20]["fixed8"] == common["accepted"]
        assert all(result[10][tag] >= result[20][tag] for tag in windows)
        assert all(r["serviceOnly"] >= r["withQueue"] for r in result.values())
        out["results"][name] = result
        print(name, result, flush=True)
    write(TIMING, out)


if __name__ == "__main__":
    main()
