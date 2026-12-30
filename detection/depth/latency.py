"""Replay fixed, stored streaming alerts with the corresponding measured packet costs."""

import numpy as np

from ..bird_end import endpoint, merged
from ..cadence.score import queued
from ..nemotune.precision import start_ms
from ..score import pair
from .common import sha
from .evaluate import locked
from .fresh import edited, ground_truth
from .profile import DEST, GROUPS
from .validate import read_verified, rule_key


def score(row, output, config, waits):
    """Apply the same 10 ms editor and charge every later extension its own wait."""
    assert not output["shift"] and output["id"] == row["id"]
    assert output["packets"] == len(waits) and row["samples"] == output["samples"]
    ms = config["ms"]
    times = []
    spans = {}
    for event in output["events"][rule_key(config)]:
        t, label = event["time"], event["label"]
        k = t // 20 - 1
        assert t == (k + 1) * 20 and k >= 0
        cost = float(waits[k])
        active = [
            (t + j * 20, v, float(waits[k + j]))
            for j, v in enumerate(event["active"], 1)
        ]
        end = min(
            row["samples"] / 16, endpoint(t, ms, cost, active, config["extension"])
        )
        left = start_ms(t, cost, ms, 10)
        times.append(cost)
        if left < end:
            spans[(label, t)] = (left, end)
    bounds = [a["times"] for a in row["events"]]
    labels = [a["label"] for a in row["events"]]
    paired = pair({"labels": labels, "times": bounds}, spans)
    words = []
    for i, (a, b) in enumerate(bounds):
        p = row["events"][i]["first"]
        left, right = spans.get((labels[i], paired.get(i)), (0, 0))
        words.append(int(left <= (a if p is None else p) and b <= right))
    return words, merged(spans.values()), times


def rows(profiles):
    """Use the zero-offset 91 clips. Compare the same saved decisions at both speeds."""
    doc = locked()
    data = [r for k in GROUPS for r in ground_truth(k)]
    assert len(data) == 91
    for name, trace in profiles.items():
        if name == "teacher":
            continue
        assert not any(trace["alert_changes"].values())
        file = DEST / (name + ".npz")
        assert sha(file) == trace["trace"]
        with np.load(file, allow_pickle=False) as f:
            lengths = f["lengths"]
            waits = np.split(queued(f["costs"] / 1e6, lengths), lengths.cumsum()[:-1])
        events = [r for k in GROUPS for r in read_verified(name, k, True)]
        pairs = list(zip(data, events, strict=True))
        for c in doc["selected"]["per_depth"]:
            if c["tier"] != "primary" or c["name"] != name.removesuffix("-half"):
                continue
            standard = edited(pairs, c, "common")
            slow = []
            before, after = [], []
            edits = 0
            for (row, stream), a, cost in zip(pairs, standard, waits, strict=True):
                orig, saved, _ = score(row, stream, c, np.full_like(cost, 8.0))
                assert orig == [word["accepted"] for word in a["words"]]
                assert saved == a["cuts"]
                timed, cuts, dt = score(row, stream, c, cost)
                before.extend(orig)
                after.extend(timed)
                slow.extend(dt)
                edits += cuts != saved
            assert len(before) == len(after) == 99
            delta = np.subtract(after, before)
            yield [
                c["ms"],
                name,
                len(slow),
                f"{max(slow):.2f}",
                sum(t > 10 for t in slow),
                edits,
                sum(before),
                sum(after),
                int(np.sum(delta > 0)),
                int(np.sum(delta < 0)),
            ]
