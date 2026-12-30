"""Offline word-localization reference on the same transfer speech. No full text is saved."""

from collections import Counter, defaultdict
from pathlib import Path
import time
import json


from matchbox.vocabulary import RATE, LABEL, words
from scripts.nv_assets import ASSETS, MODELS
from scripts.nv_label import enable_equal_length_batches, parakeet_marks
from .corpus import ROOT, write, digest
from .field import recordings, wave, SETS
from .progress import report
from .replay import order_hash

WIDTH = 20 * RATE
PAD = 2 * RATE
ORDER = ("calls", "interviews", "cv-adapt", "libri")


def ranges(n):
    for start in range(0, n, WIDTH):
        stop = min(n, start + WIDTH)
        yield max(0, start - PAD), min(n, stop + PAD), start, stop


def keep(marks, interval):
    left, _, start, stop = interval
    out = []
    for m in marks:
        center = round((m["start"] + m["end"]) * RATE / 2) + left
        if start <= center < stop:
            out.append([LABEL[m["word"]], round(center * 1000 / RATE)])
    return out


def localized(row, events, slop):
    slots = set()
    for c, point in sorted(events, key=lambda e: e[1]):
        for j, (target, (on, off)) in enumerate(zip(row["labels"], row["times"], strict=True)):
            if j not in slots and target == c and abs(point - (on + off) / 2) <= slop:
                slots.add(j)
                break
    return slots


def metrics(rows, events):
    counts = Counter(targets=0, matched=0, relaxed=0, false=0, clean_samples=0, positive_extra=0)
    perword = defaultdict(Counter)
    for r, alerts in zip(rows, events, strict=True):
        if not r["labels"]:
            counts.update(false=len(alerts), clean_samples=r["samples"])
            continue
        matches = localized(r, alerts, 500)
        counts.update(
            targets=len(r["labels"]),
            matched=len(matches),
            relaxed=len(localized(r, alerts, 1000)),
            positive_extra=len(alerts) - len(matches),
        )
        for i, word in enumerate(r["words"]):
            perword[word].update(targets=1, matched=int(i in matches))
    hours = counts["clean_samples"] / RATE / 3600
    return dict(
        counts,
        clean_hours=hours,
        false_rate=counts["false"] / hours if hours else None,
        words=dict(perword),
    )


def decode(model, windows):
    import mlx.core as mx
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram

    if not windows or len(set(map(len, windows))) != 1:
        raise ValueError("Expected windows of the same length")
    mels = [
        log_mel_spectrogram(mx.array(x, dtype=mx.float16), model.preprocessor_config)
        for x in windows
    ]
    data = model.decode(mx.concatenate(mels, axis=0))
    batches = []
    for result in data:
        marks = parakeet_marks(result)
        check = [w for w in words(result.text.replace("’", "'")) if w in LABEL]
        if [m["word"] for m in marks] != check:
            raise ValueError("Token and transcription word counts differ")
        batches.append(marks)
    if len(batches) != len(windows):
        raise ValueError("Recognizer omitted a recording")
    return batches


def run(model, cohort, sha):
    import mlx.core as mx

    rows = recordings(cohort)
    folder = ROOT / "replay" / "offline" / cohort
    folder.mkdir(exist_ok=True, parents=True)
    stamp = folder / "inputs.json"
    settings = dict(order=order_hash(rows), weights=sha, code=digest(Path(__file__)))
    if stamp.exists() and json.loads(stamp.read_text()) != settings:
        raise ValueError("Mismatched existing reference")
    write(stamp, settings)
    start = time.monotonic()
    cap = 1 if cohort == "calls" else 64
    all_events = []
    total = sum(r["samples"] for r in rows)
    done = fresh = 0
    for offset in range(0, len(rows), cap):
        sub = rows[offset : offset + cap]
        items = folder / f"marks-{offset:05}.json"
        n = sum(r["samples"] for r in sub)
        if items.is_file():
            events = json.loads(items.read_text())
        else:
            events = [[] for r in sub]
            signals = [wave(r) for r in sub]
            groups = defaultdict(list)
            for j, x in enumerate(signals):
                for part in ranges(len(x)):
                    groups[part[1] - part[0]].append((j, part))
            for group in groups.values():
                for k in range(0, len(group), 6):
                    block = group[k : k + 6]
                    local = [signals[j][p[0] : p[1]] for j, p in block]
                    for (j, part), marks in zip(block, decode(model, local), strict=True):
                        events[j].extend(keep(marks, part))
            for seq in events:
                seq.sort(key=lambda p: p[1])
            write(items, events)
            fresh += n
            del signals, local
            mx.clear_cache()
        if len(events) != len(sub):
            raise ValueError("Incomplete offline prediction")
        all_events += events
        done += n
        elapsed = time.monotonic() - start
        print(cohort, len(all_events), "/", len(rows), "elapsed", round(elapsed, 1), flush=True)
        report(
            phase=11,
            field_set=SETS.index(cohort) + 1,
            done=done,
            total=total,
            batch=len(all_events),
            batches=len(rows),
            elapsed=elapsed,
            eta=(elapsed * (total - done) / fresh if fresh else 0),
        )
    result = metrics(rows, all_events)
    write(folder / "summary.json", result)
    print("Offline", cohort, result, flush=True)


def main():
    import mlx.core as mx
    from mlx_audio.stt import load_model

    root = ASSETS / MODELS["asr"]
    sha = digest(root / "model.safetensors")
    mx.set_cache_limit(512 * 2**20)
    model = load_model(str(root.resolve()))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    enable_equal_length_batches(model)
    for cohort in ORDER:
        run(model, cohort, sha)


if __name__ == "__main__":
    main()
