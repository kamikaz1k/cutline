"""Rebuild 500 ms podcast edits and check the same speech before and after.

Use the saved 4-bit signal and backlog, without invoking the streaming model.
Only aggregate counts leave memory. The recognizer never controls the edits.
"""

import argparse
from collections import Counter, defaultdict
import time

import numpy as np

from matchbox.vocabulary import LABEL
from scripts.nv_assets import ASSETS, MODELS
from scripts.nv_label import enable_equal_length_batches
from scripts.nv_listen import decode, score
from .audit_replay import read, records
from .corpus import ROOT, audio, dataset, digest, write
from .first_sound import cut, status
from .mask500 import crops, load_window, intersect
from .phone_alignment import anchors, FILE as PHONE_FILE
from .progress import report
from .render500 import Delay, BLOCK
from .score import pair

MODES = ("blend", "stagedtext")
FOLDER = ROOT / "replay" / "int4" / "podcasts"
CHUNK = 24


def share_progress(done, total, elapsed, *, finished=False):
    if not 0 <= done <= total or total <= 0 or (finished and done != total):
        raise ValueError("Incomplete playback check")
    report(
        phase=15,
        done=done,
        total=total,
        batch=(done + CHUNK - 1) // CHUNK,
        batches=(total + CHUNK - 1) // CHUNK,
        elapsed=elapsed,
        eta=elapsed * (total - done) / done if done else 0,
        playback_complete=int(finished),
    )


def play(window, x, events, costs):
    """Reproduce every original 20 ms callback. The input is signed 16-bit mono."""
    count = Counter(tick for _, tick in events)
    ring = Delay(window)
    blocks = []
    while ring.written < len(x):
        start = ring.input_ms * 16
        tick = ring.input_ms + 20
        block = x[start : start + BLOCK]
        if len(block) < BLOCK:
            block = np.pad(block, (0, BLOCK - len(block)))
        edited = ring.push(block, costs[tick] if count[tick] else 0, count[tick])
        if edited is not None:
            blocks.append(edited)
    spans = [(a, min(b, len(x))) for a, b in ring.intervals if a < len(x)]
    if spans != crops(window, events, costs, len(x)):
        raise ValueError("Edits do not agree with recorded timing")
    y = np.concatenate(blocks)[: len(x)]
    prev = 0
    for a, b in spans:
        if not np.array_equal(y[prev:a], x[prev:a]) or np.abs(y[a:b].astype("i4")).max() > 1800:
            raise ValueError("Incorrect waveform outside or inside edit")
        prev = b
    if not np.array_equal(y[prev:], x[prev:]):
        raise ValueError("Incorrect final samples")
    return y, spans


def group(row, alerts, costs, window):
    """For a single marked word, associate the correct class and timing exactly once."""
    if len(row["times"]) != 1:
        return "multiple"
    t = pair(row, alerts).get(0)
    interval = None if t is None else window.interval(t, costs[t], row["samples"])
    a, b = row["times"][0]
    covered = intersect((16 * a, 16 * b), interval)
    return "full" if covered == (b - a) * 16 else "partial" if covered else "miss"


def single_cut(row, events, costs, window, transition):
    """Isolate the effect of one matching edit on one target, without other beeps."""
    if len(row["times"]) != 1 or len(events) != 1:
        return None
    tick = pair(row, events).get(0)
    if tick is None:
        return None
    edit = window.interval(tick, costs[tick], row["samples"])
    return status(row["times"][0], transition, edit)


def prepare(rows, rec, wait):
    window = load_window()
    for row, log in zip(rows, rec, strict=True):
        if row["id"] != log["id"]:
            raise ValueError("Reordered speech")
        if not row["times"]:
            continue
        t = wait[row["id"]]
        x = (audio(row) * 32768).astype(np.int16)
        y = {}
        for name in MODES:
            events = log["events"][name]
            edited, spans = play(window, x, events, t)
            y[name] = edited, sum(b - a for a, b in spans), group(row, events, t, window)
        yield row, x, y


def alternate_tone(x, edit, scheduled_end):
    """Apply a single already scheduled interval using the renderer's tone."""
    a, b = edit
    if not 0 <= a < b <= len(x) or b != min(len(x), scheduled_end):
        raise ValueError("Invalid single edit")
    samples = np.arange(b - a)
    # The real stream schedules its fade before it knows where a file ends.
    # A recording ending inside a beep truncates it without an earlier fade.
    scale = np.clip(np.minimum(samples, scheduled_end - a - 1 - samples) / 80, 0, 1)
    y = x.copy()
    y[a:b] = np.rint(1800 * scale * np.sin(2 * np.pi * 800 * samples / 16000)).astype(np.int16)
    return y


def opening_edits(row, x, original, events, costs, window, first):
    """Additional predeclared simulations only for one target and one matching beep."""
    if len(row["times"]) != 1 or len(events) != 1 or first is None:
        return {}
    t = pair(row, events).get(0)
    if t is None:
        return {}
    fixed = window.interval(t, costs[t], len(x))
    scheduled_end = (t + window.forward) * 16
    expected = alternate_tone(x, fixed, scheduled_end) if fixed is not None else x
    if not np.array_equal(original, expected):
        raise ValueError("Independent tone calculation disagreed with the 500 ms stream")
    out = {}
    for delay in (99, 250):
        edit = cut(window, delay, t, costs[t], len(x))
        if status(row["times"][0], first, edit) == "first_only":
            out[str(delay)] = alternate_tone(x, edit, scheduled_end)
    return out


def recognize(model, part, extras=None):
    """Compare like with like. Encode equal PCM once across all three inputs."""
    queue = []
    indices = []
    for row, x, outputs in part:
        unique = []
        keys = {}
        samples = {"source": x, **{k: v[0] for k, v in outputs.items()}}
        if extras:
            samples.update(extras[row["id"]])
        for name, wave in samples.items():
            for k, ref in unique:
                if np.array_equal(wave, ref):
                    keys[name] = k
                    break
            else:
                pos = len(queue)
                queue.append(wave.astype(np.float32) / 32768)
                keys[name] = pos
                unique.append((pos, wave))
        indices.append(keys)
    decoded = decode(model, queue)
    if len(decoded) != len(queue) or any(r is None for r in decoded):
        raise ValueError("Incomplete check")
    return [{k: decoded[i] for k, i in keys.items()} for keys in indices]


def recognition_model(device):
    import mlx.core as mx

    target = {"cpu": mx.cpu, "gpu": mx.gpu}[device]
    mx.set_default_device(target)
    if device == "gpu":
        mx.set_cache_limit(512 * 2**20)
    from mlx_audio.stt import load_model

    model = load_model(str((ASSETS / MODELS["asr"]).resolve()))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    enable_equal_length_batches(model)
    if mx.default_device() != target:
        raise ValueError("Wrong device for the offline recognizer")
    return model


def main():
    from itertools import islice

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-only", action="store_true", help="Skip the offline recognizer")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--opening-probe",
        action="store_true",
        help="Check first-sound-only exposures separately at 99 and 250 ms",
    )
    args = parser.parse_args()
    rows = dataset("test")
    rec, wait, *_ = records(FOLDER, rows)
    masks = read(FOLDER / "mask500.json")
    if masks["source"] != digest(FOLDER / "summary.json"):
        raise ValueError("Mismatched edit analysis")
    counters = {k: Counter() for k in MODES}
    strata = {k: defaultdict(Counter) for k in MODES}
    sounds = {k: defaultdict(Counter) for k in MODES}
    transitions = anchors(rows) if args.opening_probe or PHONE_FILE.is_file() else {}
    opening = defaultdict(Counter)
    probed = Counter()
    decisions = {r["id"]: r["events"] for r in rec}
    window = load_window()
    clips = same = 0
    iterator = prepare(rows, rec, wait)
    total = masks["policies"][MODES[0]]["positive_clips"]
    if not args.samples_only:
        share_progress(0, total, 0)
    model = None if args.samples_only else recognition_model(args.device)
    if model is not None:
        print(f"Parakeet on {args.device}, {total} clips", flush=True)
    started = time.monotonic()
    while part := list(islice(iterator, CHUNK)):
        extras = {}
        if args.opening_probe:
            for row, x, output in part:
                key = row["id"]
                extras[key] = opening_edits(
                    row,
                    x,
                    output["stagedtext"][0],
                    decisions[key]["stagedtext"],
                    wait[key],
                    window,
                    transitions[key][0][0],
                )
                probed.update(extras[key].keys())
        results = [None] * len(part) if model is None else recognize(model, part, extras)
        for (row, x, output), heard in zip(part, results, strict=True):
            clips += 1
            if heard is not None:
                before = heard["source"]
                same += int(before == Counter(LABEL[t] for t in row["offline"]))
                for delay in extras.get(row["id"], {}):
                    scores = score(Counter(row["labels"]), before, heard[delay])
                    opening[delay].update(scores)
                    if row["labels"][0] == 1:
                        opening[delay + "_f"].update(scores)
            for name, (_, n, label) in output.items():
                counters[name].update(samples=len(x), edited=n, changed=int(n > 0))
                if heard is not None:
                    values = score(Counter(row["labels"]), before, heard[name])
                    counters[name].update(values)
                    strata[name][label].update(values)
                    key = row["id"]
                    if transitions and len(row["times"]) == 1:
                        category = single_cut(
                            row, decisions[key][name], wait[key], window, transitions[key][0][0]
                        )
                        if category is not None:
                            sounds[name][category].update(values)
        elapsed = time.monotonic() - started
        if model is not None and clips < total:
            share_progress(clips, total, elapsed)
        print(clips, "clips", round(elapsed, 1), "seconds", flush=True)
    for name, result in counters.items():
        ref = masks["policies"][name]
        if result["edited"] != ref["positive_removed"] or clips != ref["positive_clips"]:
            raise ValueError("Different number of changed samples")
        if model is not None and result["reference"] != ref["targets"]:
            raise ValueError("Different number of target occurrences")
    print(counters)
    if args.opening_probe:
        print("Additional single-target edits", probed)
        if model is not None and any(opening[k]["reference"] != n for k, n in probed.items()):
            raise ValueError("Missing first-sound recognition check")
    if model is not None:
        write(
            ROOT / "playback-check.json",
            dict(
                clips=clips,
                device=args.device,
                same_original_classes=same,
                modes=counters,
                single_word_groups=strata,
                single_word_single_alert=sounds,
                opening_only_stagedtext=opening,
                phone_anchors=digest(PHONE_FILE) if transitions else None,
                source=digest(FOLDER / "mask500.json"),
                offline=digest(ASSETS / MODELS["asr"] / "model.safetensors"),
            ),
        )
        share_progress(clips, total, time.monotonic() - started, finished=True)


if __name__ == "__main__":
    main()
