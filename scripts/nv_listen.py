"""Re-transcribe speech before and after the native beep, keeping aggregate counts only.

Clip positions are aligned to 20 ms blocks. Two seconds of zero padding isolate
neighboring items and exceed the context plus the 500 ms playback buffer.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import wave

import numpy as np

from matchbox.vocabulary import LABEL, RATE, words
from .nv_assets import ASSETS, MODELS
from .nv_label import enable_equal_length_batches, grouped
from .nv_transfer import BASE

DEFAULT = Path("apple/Assets")
TEST = BASE.parent / "podcast/test/index.jsonl"
STREAM = BASE.parent / "censor-stream"
GAP = 2 * RATE


def waveform(path):
    with wave.open(str(path), "rb") as w:
        if (w.getsampwidth(), w.getframerate(), w.getnchannels()) != (2, RATE, 1):
            raise ValueError("Unexpected input format")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def join(audio):
    stream = [np.zeros(GAP, np.float32)]
    offsets = []
    cursor = GAP
    for x in audio:
        offsets.append((cursor, cursor + len(x)))
        pad = GAP + (-len(x)) % 320
        stream.extend((x, np.zeros(pad, np.float32)))
        cursor += len(x) + pad
    return np.concatenate(stream).astype("<f4"), offsets


def render(clips, assets):
    x, spans = join(clips)
    p = subprocess.run(
        [STREAM, assets, "beep", "500"], input=x.tobytes(), stdout=subprocess.PIPE, check=True
    )
    y = np.frombuffer(p.stdout, dtype="<f4")
    if y.size != x.size or not np.isfinite(y).all():
        raise ValueError("Native stream length or sample error")
    return [y[a:b] for a, b in spans]


def decode(model, waves):
    import mlx.core as mx
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

    rows = [dict(index=i, seconds=len(x) / RATE) for i, x in enumerate(waves)]
    results = [None] * len(waves)
    for group in grouped(rows, 10):
        mels = [
            log_mel_spectrogram(
                mx.array(waves[r["index"]], dtype=mx.float16), model.preprocessor_config
            )
            for r in group
        ]
        votes = model.decode(mx.concatenate(mels, axis=0))
        for row, v in zip(group, votes, strict=True):
            results[row["index"]] = Counter(
                LABEL[t] for t in words(v.text.replace("’", "'")) if t in LABEL
            )
    mx.clear_cache()
    return results


def score(reference, before, after):
    heard = before & reference
    remaining = heard & after
    return dict(
        reference=sum(reference.values()),
        recognized_before=sum(heard.values()),
        still_recognized=sum(remaining.values()),
        no_longer_recognized=sum(heard.values()) - sum(remaining.values()),
        new_target_predictions=sum((after - before).values()),
    )


def share_counts(results, total, *, finished=False):
    """Only a completed run publishes the recognizer comparison."""
    from matchbox.podcast_report import verification

    a, b = results["original"], results["candidate"]
    if a["clips"] != b["clips"] or a["recognized_before"] != b["recognized_before"]:
        raise ValueError("Both detectors must be replayed on the same samples")
    data = dict(heard_done=b["clips"], heard_total=total, heard_complete=int(finished))
    if finished:
        if b["clips"] != total:
            raise ValueError("Partial speech recognition result")
        data.update(
            recognized_before=b["recognized_before"],
            recognized_original=a["still_recognized"],
            recognized_candidate=b["still_recognized"],
        )
    verification(**data)


def heldout():
    selection = json.loads((BASE / "validation/selection.json").read_text())
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != selection["manifests"]["test"]:
        raise ValueError("Test set changed after freezing")
    for line in TEST.read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "test":
            raise ValueError("Wrong split")
        if row["events"]:
            yield TEST.parent / row["audio"], row["events"], row["seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--dashboard", action="store_true", help="Publish aggregate podcast counts to the monitor"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not args.demo and not args.candidate:
        p.error("The full comparison needs both sets of native assets")
    if args.demo and args.dashboard:
        p.error("Only the full podcast comparison can update the monitor")
    if args.demo:
        sample = DEFAULT / "Example.wav"
        events = [
            e for r in json.loads(sample.with_suffix(".json").read_text()) for e in r["events"]
        ]
        sources = [(sample, events, len(waveform(sample)) / RATE)]
    else:
        sources = sorted(heldout(), key=lambda x: x[-1])
    models = {"original": DEFAULT}
    if args.candidate:
        models["candidate"] = args.candidate
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import mlx.core as mx
    from mlx_audio.stt import load_model

    mx.set_cache_limit(768 * 1024**2)
    model = load_model(str((ASSETS / MODELS["asr"]).resolve()))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    enable_equal_length_batches(model)
    results = {k: Counter() for k in models}
    if args.dashboard:
        share_counts(results, len(sources))
    start = time.monotonic()
    for i in range(0, len(sources), 64):
        group = sources[i : i + 64]
        clips = [waveform(file) for file, _, _ in group]
        references = [Counter(LABEL[e["word"]] for e in events) for _, events, _ in group]
        base = decode(model, clips)
        for name, assets in models.items():
            out = render(clips, assets)
            changed = [
                j
                for j, (x, y) in enumerate(zip(clips, out, strict=True))
                if not np.array_equal(x, y)
            ]
            updated = base.copy()
            if changed:
                for j, recognized in zip(
                    changed, decode(model, [out[j] for j in changed]), strict=True
                ):
                    updated[j] = recognized
            for ref, before, after in zip(references, base, updated, strict=True):
                results[name].update(score(ref, before, after))
            results[name].update(clips=len(group), changed=len(changed))
        if args.dashboard:
            share_counts(results, len(sources))
        print(
            i + len(group),
            len(sources),
            "clips",
            round(time.monotonic() - start, 1),
            "seconds",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"demo": args.demo, "native_beep": results}, indent=2) + "\n"
        )
    if args.dashboard:
        share_counts(results, len(sources), finished=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
