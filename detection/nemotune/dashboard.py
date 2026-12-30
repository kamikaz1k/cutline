"""Publish aggregate numerical counters for the local dashboard. No clip data."""

import argparse

from .artifacts import LOCK, locked
from .evaluate import SUMMARY_FILE
from .policy import REFERENCES
from .precision import PRECISION
from .shared import BASE, BUDGETS, ROOT, digest, publish, read
from .stream import DEST
from .timing import TIMING

FIELDS = (
    "accepted",
    "full",
    "open",
    "ordinary",
    "confusable",
    "unmatched",
    "matched",
    "ordinaryMS",
    "confusableMS",
    "pastMS",
    "extraMS",
)


def counters(data):
    result = {"targets": 938, "ready": 1}

    def record(ms, name, scores):
        assert scores["n"] == result["targets"]
        for k in FIELDS:
            result[f"{ms}_{name}_{k}"] = scores[k]

    for ms in BUDGETS:
        s = str(ms)
        prior = data["baselines"][s]
        for key, name in (
            (REFERENCES[ms], "prior"),
            ("adaptive", "adaptive"),
            ("nemotron", "nemo"),
            ("verifier-matched", "verifier"),
        ):
            record(ms, name, prior[key])
        for tag in ("primary", "strict", "matched", "adaptive"):
            for family in ("tuned", "frozen"):
                row = data["results"][s][family + "-" + tag]
                record(ms, family + "_" + tag, row["stats"])
            row = data["results"][s]["tuned-" + tag]
            assert row["reference"] == REFERENCES[ms]
            assert row["pass"] == all(
                row["stats"][k] <= prior[REFERENCES[ms]][k] for k in ("ordinary", "confusable")
            )
            for ref, name in (
                (REFERENCES[ms], "prior"),
                ("adaptive", "adaptive"),
                ("nemotron", "nemo"),
                ("verifier-matched", "verifier"),
                ("frozen-" + tag, "frozen"),
            ):
                changes = row["versus"][ref]
                for key in ("lostPass", "addedPass", "rescued", "newOpen"):
                    result[f"{ms}_{tag}_{name}_{key}"] = changes[key]
    return result


def push(player=False, done=False):
    locked()
    data = read(SUMMARY_FILE)
    assert digest(LOCK) == data["lock"]
    values = counters(data)
    billing = ROOT / "billing.json"
    if billing.is_file():
        values.update(usd=float(read(billing)["usd"]))
    if PRECISION.is_file():
        grid = read(PRECISION)
        assert (
            grid["source"] == digest(SUMMARY_FILE) and grid["safety"] == 20 and grid["grid"] == 10
        )
        row = grid["results"]["250"]
        # A separate post-test engineering comparison, never used to pick a threshold.
        original = data["results"]["250"]["tuned-matched"]["stats"]
        fine = row["matched"]["stats"]
        assert all(
            fine[k] == original[k] for k in ("ordinary", "confusable", "unmatched", "matched")
        )
        interval = row["matched"]["intervals"]["targets"]["passPP"]
        values.update(
            grid_before=original["accepted"],
            grid_after=fine["accepted"],
            grid_prior=row["prior"]["accepted"],
            grid_base=data["baselines"]["250"][REFERENCES[250]]["accepted"],
            grid_lower=interval[0],
            grid_upper=interval[1],
        )
    if player:
        assert (DEST / "listen.html").stat().st_size > 10_000
        values.update(player=1)
    if done:
        stream = read(DEST / "test-scores.json")
        prior = read(BASE / "continuous" / "test-scores.json")
        alt = read(BASE / "continuous" / "test-alternatives.json")
        audio_grid = read(DEST / "test-grid.json")
        assert audio_grid["source"] == digest(DEST / "test-scores.json")
        assert stream["source"] == prior["source"] == alt["source"]
        assert prior["lock"] == alt["selection"] == digest(BASE / "lock.json")
        assert digest(LOCK) == stream["lock"]
        if TIMING.is_file():
            sensitivity = read(TIMING)
            assert sensitivity["source"] == digest(SUMMARY_FILE)
            assert sensitivity["evidence"] == stream["processing"]["tuned8"]["evidence"]
            sim = sensitivity["results"]
            values.update(
                grid_service_base=sim["prior"]["10"]["withQueue"],
                grid_service_tuned=sim["tuned-matched"]["10"]["withQueue"],
                grid_ready20=sensitivity["queueLe20"],
            )
        for ms in BUDGETS:
            row = stream["results"][str(ms)]
            p = stream["processing"][row["name"]]
            s = row["measured"]
            original = (
                alt["results"]["250"]["direct"]
                if ms == 250
                else prior["results"][str(ms)][REFERENCES[ms]]
            )
            assert s["words"] == original["words"]
            # Mute grid changes never alter the raw alert times or labels.
            bucket = audio_grid["results"][str(ms)]
            for key, prefix in (
                ("upper" if ms == 250 else "baseline", "prior_"),
                ("primary", ""),
                ("strict", "strict_"),
                ("matched", "matched_"),
            ):
                counts = bucket[key]["unmatchedByTick"]
                assert sum(counts.values()) == bucket[key]["alerts"] - bucket[key]["matched"]
                values.update(
                    {
                        f"live_{ms}_{prefix}{kind}": counts[kind]
                        for kind in ("ordinary", "confusable")
                    }
                )
            values.update(
                {f"live_{ms}_prior_{k}": original[k] for k in ("accepted", "open", "controlMS")}
            )
            values.update(
                {f"live_{ms}_{k}": s[k] for k in ("accepted", "open", "controlMS", "words")}
            )
            values.update({f"live_{ms}_{k}": p["service"][k] for k in ("p50", "p99")})
            for tier in ("strict", "matched"):
                variant = stream["variants"][tier][str(ms)]
                values.update(
                    {
                        f"live_{ms}_{tier}_{k}": variant["measured"][k]
                        for k in ("accepted", "open", "controlMS", "words")
                    }
                )
                values.update(
                    {
                        f"live_{ms}_{tier}_{k}": stream["processing"][variant["name"]]["service"][k]
                        for k in ("p50", "p99")
                    }
                )
        values.update(finished=1, running=0)
    publish(**values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--player", action="store_true")
    p.add_argument("--done", action="store_true")
    args = p.parse_args()
    push(args.player, args.done)
