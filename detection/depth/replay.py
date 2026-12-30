"""Run one local inference process at a time. This runner has no training or network steps."""

import argparse
import subprocess
import sys

from .cards import sync
from .common import ROOT, publish
from .evaluate import grade, locked, seal
from .package import TAGS

MAC = "../lfm-audio-inference-lab/.venv/bin/python"


def run(mod, *args, mac=True):
    python = MAC if mac else sys.executable
    subprocess.run([python, "-Bu", "-m", "detection.depth." + mod, *args], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "checks",
        nargs="+",
        choices=(
            "benchmark",
            "speed",
            "validation",
            "precision",
            "smallest",
            "profile",
        ),
    )
    a = p.parse_args()
    for operation in a.checks:
        if operation == "benchmark":
            doc = seal()
            primary = [
                c["name"]
                for c in doc["selected"]["per_depth"]
                if c["tier"] == "primary"
            ]
            # Return the most primary comparisons first. Every checkpoint still runs.
            ordered = sorted(TAGS, key=lambda t: -primary.count(t))
            subprocess.run(
                ["./scripts/depth_infer.command", "test", *ordered], check=True
            )
            grade()
            sync()
            continue
        doc = locked()
        assert (ROOT / "w4/results/summary.json").exists()
        # Include every checkpoint selected for a primary row, plus the single-file pick.
        chosen = {
            cfg["name"]
            for cfg in doc["selected"]["per_depth"]
            if cfg["tier"] == "primary"
        }
        chosen.add(doc["selected"]["one_model"])
        tags = [t for t in TAGS if t in chosen]
        if operation == "speed":
            comparison = ["teacher", *tags] + [
                t + "-half" for t in tags if t.startswith("d06-")
            ]
            publish(speed_total=len(comparison), speed_done=0)
            for k, tag in enumerate(comparison):
                run("stream", tag)
                sync()
                publish(speed_done=k + 1)
        if operation == "validation":
            publish(extra_candidates=len(tags), extra_complete=0)
            for k, tag in enumerate(tags):
                run("validate", tag)
                run("validate", tag, "--live")
                publish(extra_complete=k + 1)
            run("fresh", *tags, mac=False)
            sync()
        if operation == "smallest":
            # Include the smaller classifier and any six-layer snapshot used only
            # by a quieter setting. These remain separate from primary results.
            assert (ROOT / "validation/summary.json").is_file()
            six = {
                c["name"]
                for c in doc["selected"]["per_depth"]
                if c["name"].startswith("d06-")
            }
            samples = [
                name
                for t in sorted(six)
                for name in (t, t + "-half")
                if name not in tags
            ]
            assert samples
            publish(smallest_active=1, smallest_total=len(samples), smallest_done=0)
            for k, tag in enumerate(samples):
                # The 100 ms most restrictive policy uses pass twelve. Save its
                # separate mix trace for the player under the same streaming clock.
                if tag.removesuffix("-half") not in tags:
                    run("stream", tag)
                run("validate", tag)
                run("validate", tag, "--live")
                publish(smallest_done=k + 1)
            run("fresh", *tags, *samples, mac=False)
            sync()
            publish(smallest_active=0, smallest_finished=1)
        if operation == "precision":
            for tag in TAGS:
                run("precision", "dev", tag)
            run("precision", "seal", mac=False)
            for tag in TAGS:
                run("precision", "test", tag)
            run("precision", "summarize", mac=False)
            sync()
        if operation == "profile":
            from .profile import targets

            names = targets()
            publish(profile_total=len(names), profile_active=1)
            for j, t in enumerate(names):
                publish(
                    profile_done=j,
                    profile_clips=0,
                    profile_depth=24 if t == "teacher" else int(t[1:3]),
                )
                run("profile", t)
            publish(profile_active=0, profile_done=len(names))
            sync()


if __name__ == "__main__":
    main()
