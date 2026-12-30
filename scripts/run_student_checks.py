"""Run a bounded range of the offline E02 checks with progress on the private dashboard.

No fitter or network client is imported. The development and test commands are the
unchanged, pinned programs. The wrapper only reads their progress and saves logs.
"""

import argparse
import os
import re
import subprocess
import time
from itertools import accumulate
from pathlib import Path

from detection.student.shared import ROOT, digest, publish, read

CPU = ".trainenv/bin/python"
MLX = "../lfm-audio-inference-lab/.venv/bin/python"
# Keep the public stage numbers stable across restarts.
STAGES = [
    (-1, "infer-dev", MLX, "predict dev"),
    (0, "select", CPU, "evaluate dev"),
    (1, "infer-test", MLX, "predict test"),
    (2, "score-test", CPU, "evaluate test"),
    (3, "app", CPU, "historical --engines student"),
    (4, "replay", MLX, "compact student held other confusable ordinary long"),
    (
        5,
        "grade",
        CPU,
        "fresh_score held other confusable ordinary long --methods student",
    ),
    (6, "interviews", MLX, "independent student"),
    (7, "interview-grade", CPU, "independent score --methods student"),
    (8, "context", MLX, "context student"),
    (9, "context-grade", CPU, "context score --methods student"),
    (10, "latency", MLX, "serial student"),
    (11, "interruptions", MLX, "interruptions direct staged rapid student"),
    (
        12,
        "audibility",
        MLX,
        "audibility held other --methods staged rapid direct student",
    ),
    (13, "boundaries", MLX, "boundaries held other"),
    (14, "listen", CPU, "listen build --student"),
    (15, "report", CPU, "report --complete --student"),
]
REPLAY = {
    4: ("held", "other", "confusable", "ordinary", "long"),
    6: ("mfa",),
    8: ("context",),
}
STEPS = [item[1] for item in STAGES]


def inference_groups(selection):
    names = {r["name"] for r in selection["settings"]}
    return int(any(n.endswith("-4") for n in names)) + sum(
        n.endswith("-6") for n in names
    )


def parse_inference(line):
    match = re.fullmatch(
        r"test \[('[a-z]+-[46]'(?:, '[a-z]+-[46]')*)\] (\d+) 10610 [\d.]+", line.strip()
    )
    if match and int(match[2]) <= 10610:
        return match[1], int(match[2])


class ReplayProgress:
    """Track source duration across replays, including repeated start phases."""

    def __init__(self, playlists, names):
        self.playlists = {}
        self.names = sorted(set(names))
        clips = samples = 0
        for kind, rows in playlists.items():
            lengths = list(accumulate((r["samples"] for r in rows), initial=0))
            self.playlists[kind] = clips, samples, lengths
            clips += len(rows)
            samples += lengths[-1]
        self.samples = samples
        self.clips = clips
        self.total = len(self.names) * clips
        self.minutes = len(self.names) * samples / (16000 * 60)

    def record(self, line):
        match = re.fullmatch(
            r"([a-z]+) ([a-z]+-[46]) (\d+) / (\d+) [\d.]+", line.strip()
        )
        if not match or match[1] not in self.playlists or match[2] not in self.names:
            return
        step = self.names.index(match[2])
        base, start, lengths = self.playlists[match[1]]
        complete = int(match[3])
        if 0 < complete <= int(match[4]) == len(lengths) - 1:
            return {
                "local_done": step * self.clips + base + complete,
                "audio_done": (step * self.samples + start + lengths[complete])
                / (16000 * 60),
            }


def validate_receipts():
    if not __debug__ or Path.cwd() != Path(__file__).resolve().parents[1]:
        raise ValueError("Run in the project root with assertions enabled")
    for path, checksum in read(ROOT / "preflight.json").items():
        if digest(Path(path)) != checksum:
            raise ValueError(f"Preflight file changed: {path}")
    from detection.student.predict import run_path

    return run_path()


def run(phase, name, python, spec):
    groups = {}
    replay = None
    total = 0
    if phase >= 1:
        from detection.student.evaluate import locked

        selection = locked()
        if phase == 1:
            total = inference_groups(selection) * 10610
        if phase in REPLAY:
            replay = ReplayProgress(
                {t: read(ROOT / "fresh" / (t + ".json")) for t in REPLAY[phase]},
                (v["name"] for v in selection["primary"].values()),
            )
            total = replay.total
    start = time.monotonic()
    params = {
        "local_phase": max(0, phase),
        "local_total": total,
        "local_done": 0,
        "local_error": 0,
        "audio_total": replay.minutes if replay else 0,
        "audio_done": 0,
    }
    if phase in REPLAY:
        params.update(compact_done=0, compact_total=total)
    publish(**params)
    command = [
        python,
        "-B",
        "-u",
        "-m",
        "detection.student." + spec.split()[0],
        *spec.split()[1:],
    ]
    log = ROOT / "logs" / f"e02-{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting {name}", flush=True)
    with log.open("a") as stream:
        stream.write(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            + " "
            + " ".join(command)
            + "\n"
        )
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
                if phase == 1 and (record := parse_inference(line)):
                    key, done = record
                    groups[key] = done
                    assert sum(groups.values()) <= total
                    publish(local_done=sum(groups.values()))
                if replay and (progress := replay.record(line)):
                    publish(**progress)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
        duration = time.monotonic() - start
        print(name, round(duration, 2), "seconds", flush=True)
        stream.write(f"Completed in {duration:.3f} s\n")
    if total:
        publish(local_done=total, audio_done=replay.minutes if replay else 0)


def main(first, last):
    validate_receipts()
    if STEPS.index(last) < STEPS.index(first):
        raise ValueError("Reverse range")
    os.environ.update(
        PYTHONPATH=".:.phonemeenv",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    try:
        for step in STAGES[STEPS.index(first) : STEPS.index(last) + 1]:
            run(*step)
    except BaseException:
        publish(local_error=1)
        raise


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("first", choices=STEPS)
    args.add_argument("last", choices=STEPS)
    main(**vars(args.parse_args()))
