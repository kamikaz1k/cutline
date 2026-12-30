"""Reuse the source-driven speech sample before the recognizer screened it."""

from collections import Counter
from pathlib import Path
import json
import wave

import numpy as np

from matchbox.vocabulary import LABEL, RATE
from matchbox.podcast_report import write
from scripts.nv_dataset import audio_links, assert_disjoint
from scripts.nv_label import input_rows, read_labels
from scripts.nv_select import PLAN, digest, key, path_for, targets
from scripts.nv_transfer import BASE, PARTS

ROOT = Path("artifacts/detection")
MODEL = Path("models/detection/nemotron-3.5-asr-streaming-0.6b")
ORIGINAL = BASE.parent / "podcast"


def dataset(split):
    return [json.loads(line) for line in (ROOT / (split + ".jsonl")).read_text().splitlines()]


def audio(row):
    with wave.open(row["path"], "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16k mono signed PCM")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if len(x) != row["samples"]:
        raise ValueError("Input duration changed")
    return x


def original_rows(split):
    return {
        Path(row["audio"]).stem: row
        for row in map(json.loads, (ORIGINAL / split / "index.jsonl").read_text().splitlines())
    }


def build():
    sig = digest(PLAN)
    if sig != "423ebd1eb20dd3e4e8a6ea0beed9ad59fadfb46c1b16c21c8d0eb49720ed5929":
        raise ValueError("Input selection changed")
    planned = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    labels, sources = {}, {}
    for i in range(len(PARTS)):
        sources.update({key(r): r for r in input_rows(i, planned, sig)})
        labels.update(read_labels(i))
    if labels.keys() != planned.keys() or sources.keys() != planned.keys():
        raise ValueError("Incomplete input scan")
    cluster, excluded = audio_links(sources.values())
    membership = {}
    for row in sources.values():
        membership.setdefault(row["sha256"], set()).add(row["split"])
    splits = {s: [] for s in ("train", "dev", "test")}
    accepted = {s: original_rows(s) for s in splits}
    used = set()
    for ident, r in sorted(sources.items()):
        label = labels[ident]
        sha, split = r["sha256"], r["split"]
        if sha != label["sha256"] or sig != label["plan"]:
            raise ValueError("Stale label record")
        if r["group"] in excluded or len(membership[sha]) > 1 or sha in used:
            continue
        used.add(sha)
        old = accepted[split].get(ident)
        if not old and split == "train":
            continue  # Preserve the original training population exactly.
        spellings = targets(r["text"].split())
        if bool(spellings) != (r["kind"] == "target"):
            raise ValueError("Source selection mismatch")
        events = label.get("events", [])
        if events and [e["word"] for e in events] != spellings:
            raise ValueError("Reference mismatch")
        # Avoid exporting any transcript or non-target tokens into the experimental traces.
        rec = dict(
            id=ident,
            split=split,
            path=str(path_for(r)),
            sha256=sha,
            samples=round(r["seconds"] * RATE),
            kind=r["kind"],
            original=old is not None,
            speaker="nv-" + cluster[r["group"]],
            group_known=r["linked"],
            recording=r["doc"],
            words=spellings,
            labels=[LABEL[t] for t in spellings],
            times=[[round(e["start"] * 1000), round(e["end"] * 1000)] for e in events],
            offline=label["asr"],
        )
        if old and (old["sha256"] != sha or old["events"] != events):
            raise ValueError("Mismatch against frozen manifest")
        splits[split].append(rec)
    assert_disjoint([r for part in splits.values() for r in part])
    report = {}
    for split, rows in splits.items():
        if {r["id"] for r in rows if r["original"]} != set(accepted[split]):
            raise ValueError("Original items unaccounted for")
        summary = dict(
            clips=len(rows),
            original=len(accepted[split]),
            samples=sum(r["samples"] for r in rows),
            target_words=sum(len(r["words"]) for r in rows),
            timed_words=sum(len(r["times"]) for r in rows),
            by_kind=Counter(r["kind"] for r in rows),
            restored=Counter(r["kind"] for r in rows if not r["original"]),
            groups=len({r["speaker"] for r in rows}),
        )
        file = ROOT / (split + ".jsonl")
        buf = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        if file.exists() and file.read_text() != buf:
            raise ValueError("Refusing to change a previously assembled manifest")
        if not file.exists():
            file.write_text(buf)
        report[split] = dict(summary, sha256=digest(file))
        print(split, summary)
    return report


def counts(row, words_pred):
    expected, actual = Counter(row["labels"]), Counter(LABEL[t] for t in words_pred)
    return sum((expected & actual).values()), sum(
        (Counter(row["words"]) & Counter(words_pred)).values()
    )


def summarize_offline(rows):
    res = Counter()
    for row in rows:
        matched, literal = counts(row, row["offline"])
        n = len(row["labels"])
        if n:
            res.update(
                targets=n,
                hits=matched,
                literal=literal,
                positive_extra=len(row["offline"]) - matched,
                positive_clips=1,
                clips_all=int(matched == n),
                timed_hits=matched if row["times"] else 0,
                timed_targets=len(row["times"]),
            )
        else:
            label = "clean" if row["kind"] == "ordinary" else "near"
            res[label + "_samples"] += row["samples"]
            res[label + "_alarms"] += len(row["offline"])
            res[label + "_clips"] += 1
            res[label + "_alarm_clips"] += int(bool(row["offline"]))
    for name in ("clean", "near"):
        res[name + "_hours"] = res[name + "_samples"] / (16000 * 3600)
        res[name + "_rate"] = res[name + "_alarms"] / res[name + "_hours"]
    return dict(res)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    report = build()
    write(ROOT / "sample.json", report)
    for split in ("dev", "test"):
        stats = summarize_offline(dataset(split))
        write(ROOT / ("parakeet-" + split + ".json"), stats)
        print("Parakeet", split, stats)


if __name__ == "__main__":
    main()
