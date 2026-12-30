"""Keep the detector running across all released speech for each new podcast.

These are ordered compilations, never described as uninterrupted originals.
The same PCM and 80 ms start phase as each isolated target are preserved.
"""

import argparse
import csv
import hashlib
import io
import tarfile
import wave
from collections import Counter, defaultdict

from matchbox.vocabulary import words
from scripts.nv_select import targets
from .fresh_score import FRESH, GRADES, MODES, grade, labels, stats, trace
from .podcasts import (
    BASE,
    ENTRY,
    OUT,
    PARTS,
    PLAN_FILE,
    PUBLIC,
    inspect_wave,
    key,
    members,
    save,
    selected,
    verify,
)
from .shared import BUDGETS, digest, read, write

DEST = FRESH / "context"
IDS = (3, 6)
LOCK = DEST / "playlist-lock.json"
REFERENCE = DEST / "labels.json"
TAGS = ("held", "other")


def plan():
    DEST.mkdir(parents=True, exist_ok=True)
    positive = [r for r in selected()[0] if r["kind"] == "target"]
    assert len(positive) == 91
    doc_tags = {r["doc"]: "held" if r["group"] else "other" for r in positive}
    release = read(PLAN_FILE)
    assert digest(PUBLIC / "annotations.tar.gz") == release["annotations"]
    rows = []
    with (
        tarfile.open(PUBLIC / "annotations.tar.gz", "r:gz") as tar,
        io.TextIOWrapper(tar.extractfile(tar.next()), encoding="utf-8-sig") as stream,
    ):
        for r in csv.DictReader(stream):
            doc = r["Document"]
            if doc not in doc_tags:
                continue
            token = targets(words(r["text"].replace("’", "'")))
            a, b = float(r["start"]), float(r["end"])
            rows.append(
                dict(
                    doc=doc,
                    part=int(r["Part Number"]),
                    start=a,
                    end=b,
                    tag=doc_tags[doc],
                    targets=len(token),
                )
            )
    rows.sort(key=lambda r: (r["doc"], r["start"]))
    assert len(rows) == len(set(map(key, rows))) == 3493 and len(doc_tags) == 19
    assert {key(r) for r in rows if r["targets"]} == {r["id"] for r in positive}
    assert sum(r["targets"] for r in rows) == 99
    doc = dict(
        source=digest(PLAN_FILE),
        rows=rows,
        maxGapMS=240,
        gridMS=80,
        training=release["source"],
        parts=[PARTS[i][1] for i in IDS],
    )
    if LOCK.is_file():
        assert read(LOCK) == doc
    else:
        write(LOCK, doc)
    print(
        len(rows),
        "retained speech segments in",
        len(doc_tags),
        "episodes",
        digest(LOCK),
    )
    return doc


def read_audio(path):
    with wave.open(str(path), "rb") as f:
        assert (f.getsampwidth(), f.getframerate(), f.getnchannels()) == (2, 16000, 1)
        n = f.getnframes()
        pcm = f.readframes(n)
    assert len(pcm) == 2 * n
    return pcm


def extract(doc):
    desired = {key(r): r for r in doc["rows"]}
    old = {
        x["sha256"]
        for i in range(len(PARTS))
        for x in read(BASE / f"part-{i}.json")["rows"]
    }
    used = set()
    records = {}
    for k, r in list(desired.items()):
        p = OUT / "audio" / (k + ".wav")
        if not p.is_file():
            continue
        info = inspect_wave(p.read_bytes(), r["end"] - r["start"])
        assert info["duration_ok"] and info["sha256"] not in old
        records[k] = info
        del desired[k]
    for i in IDS:
        if not desired:
            break
        verify(i)
        print(i, "verified,", len(desired), "remaining")
        with members(i) as tar:
            for item in tar:
                if not item.isfile() or not item.name.endswith(".wav"):
                    continue
                m = ENTRY.fullmatch(item.name)
                assert m and int(m.group(1)) == i
                k = f"{m.group(2)}_{int(m.group(3))}"
                if k not in desired:
                    continue
                r = desired.pop(k)
                assert item.size <= 4 * 2**20
                raw = tar.extractfile(item).read()
                info = inspect_wave(raw, r["end"] - r["start"])
                if info["sha256"] in old or not info["duration_ok"]:
                    print(
                        "Excluded clip", k, info["duration_ok"], info["sha256"] in old
                    )
                    assert not r["targets"]
                    continue
                save(OUT / "audio" / (k + ".wav"), raw)
                records[k] = info
        print(i, len(records), "cached", len(desired), "missing")
    for k, r in desired.items():
        assert not r["targets"], k
    kept = {}
    # Only retain a source waveform once, preferring a labelled occurrence.
    for r in sorted(doc["rows"], key=lambda x: -x["targets"]):
        k = key(r)
        if k not in records:
            continue
        info = records[k]
        sha = info["sha256"]
        if sha in used:
            assert not r["targets"]
            continue
        kept[k] = sha
        used.add(sha)
    doc = dict(source=digest(LOCK), kept=kept)
    path = DEST / "kept.json"
    if path.exists():
        assert read(path) == doc
    else:
        write(path, doc)
    print(len(kept), "verified unique segments")


def start_at(cursor, gap, max_gap=240, grid=80):
    """Keep one fixed packet phase. Never trim or stretch a speech segment."""
    samples = grid * 16
    wanted = cursor + round(16 * min(max_gap, max(0, gap)))
    return ((wanted + samples - 1) // samples) * samples


def join(doc):
    meta = read(DEST / "kept.json")
    assert meta["source"] == digest(LOCK)
    target = {r["id"]: r for tag in TAGS for r in labels(tag)}
    by_doc = defaultdict(list)
    for r in doc["rows"]:
        if key(r) in meta["kept"]:
            by_doc[r["doc"]].append(r)
    output = []
    for i, (name, parts) in enumerate(sorted(by_doc.items())):
        ident = f"episode_{i:02d}"
        dest = DEST / (ident + ".wav")
        last = 0
        signal = bytearray()
        events = []
        locs = []
        count = 0
        group = None
        for r in parts:
            gap = (r["start"] - last) * 1000 if signal else 0
            assert gap >= -1e-4
            offset = start_at(len(signal) // 2, gap, doc["maxGapMS"], doc["gridMS"])
            assert offset % 1280 == 0 and 0 <= offset - len(signal) // 2 < 5120
            signal.extend(bytes(2 * offset - len(signal)))
            k = key(r)
            x = read_audio(OUT / "audio" / (k + ".wav"))
            assert hashlib.sha256(x).hexdigest() == meta["kept"][k]
            signal.extend(x)
            last = r["end"]
            count += len(x) // 2
            if k not in target:
                continue
            t = target[k]
            assert t["sha256"] == meta["kept"][k] and t["doc"] == name
            assert group in (None, t["group"])
            group = t["group"]
            for j, e in enumerate(t["events"]):
                pos = offset // 16
                first = e["first"] + pos if e["first"] is not None else None
                events.append(dict(e, times=[a + pos for a in e["times"]], first=first))
                locs.append(dict(id=k, index=j, offset=pos))
        assert events and group
        sha = hashlib.sha256(signal).hexdigest()
        if not dest.exists():
            with wave.open(str(dest), "wb") as f:
                f.setparams((1, 2, 16000, len(signal) // 2, "NONE", "not compressed"))
                f.writeframes(signal)
        assert hashlib.sha256(read_audio(dest)).hexdigest() == sha
        output.append(
            dict(
                id=ident,
                path=str(dest),
                samples=len(signal) // 2,
                sha256=sha,
                speechSamples=count,
                events=events,
                raw_count=len(events),
                group=group,
                tag=parts[0]["tag"],
                original=locs,
                agrees=all(e["agrees"] for e in events),
            )
        )
    assert len(output) == 19
    assert Counter(r["tag"] for r in output for e in r["events"]) == {
        "held": 22,
        "other": 77,
    }
    playlist = [
        dict({k: r[k] for k in ("id", "path", "samples", "sha256")}, shift=0)
        for r in output
    ]
    for path, value in ((REFERENCE, output), (FRESH / "context.json", playlist)):
        if path.is_file():
            assert read(path) == value
        else:
            write(path, value)
    for tag in TAGS:
        take = [r for r in output if r["tag"] == tag]
        print(
            tag,
            len(take),
            "recordings",
            sum(len(r["events"]) for r in take),
            "targets",
            sum(r["speechSamples"] for r in take) / 57600000,
            "speech h",
            sum(r["samples"] for r in take) / 57600000,
            "playlist h",
        )


def versus_isolated(records, data, method, tag, ms, mode):
    isolated = read(GRADES / f"{method}-{tag}-{ms}-{mode}.json")
    source = {(w["id"], w["index"]): w for c in isolated["clips"] for w in c["words"]}
    pairs = []
    for rec, ref in zip(records, data, strict=True):
        for w, r in zip(rec["words"], ref["original"], strict=True):
            old = source.pop((r["id"], r["index"]))
            assert old["word"] == w["word"] and all(
                w[k] == old[k] + r["offset"] for k in ("a", "b", "p")
            )
            pairs.append((old, w))
    assert not source and len(pairs) == isolated["stats"]["n"]
    gained = sum(a["accepted"] < b["accepted"] for a, b in pairs)
    lost = sum(a["accepted"] > b["accepted"] for a, b in pairs)
    return dict(
        gains=gained,
        losses=lost,
        isolated=isolated["stats"]["accepted"],
        audibleChange=sum(b["open"] - a["open"] for a, b in pairs),
    )


def score(methods):
    rows = read(REFERENCE)
    for tag in TAGS:
        data = [r for r in rows if r["tag"] == tag]
        for method in methods:
            out = {}
            for ms in (500,) if method == "direct" else BUDGETS:
                modes = {}
                for mode in MODES:
                    records = [
                        grade(r, trace(r, method, 0), method, ms, mode) for r in data
                    ]
                    s = stats(records)
                    check = versus_isolated(records, data, method, tag, ms, mode)
                    assert (
                        s["accepted"]
                        == check["isolated"] + check["gains"] - check["losses"]
                    )
                    file = GRADES / f"{method}-carry{tag}-{ms}-{mode}.json"
                    write(file, dict(clips=records, stats=s, change=check))
                    modes[mode] = dict(
                        stats=s, file=file.name, sha=digest(file), change=check
                    )
                out[str(ms)] = modes
                print(
                    tag,
                    method,
                    ms,
                    modes["app"]["stats"]["accepted"],
                    modes["app"]["change"],
                )
            write(GRADES / f"{method}-carry{tag}.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prep", "direct", "student", "score"))
    p.add_argument(
        "--methods", nargs="+", default=["staged", "rapid", "direct", "acoustic"]
    )
    args = p.parse_args()
    if args.stage == "prep":
        data = plan()
        extract(data)
        join(data)
    elif args.stage == "score":
        score(args.methods)
    else:
        from .compact import main

        main(args.stage, ["context"], 0.1)
