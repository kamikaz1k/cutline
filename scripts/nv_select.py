"""Build the speaker-linked split before inference and import only selected speech."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import contextlib
import tempfile
from pathlib import Path
import json
import random
import re
import tarfile
import wave

from matchbox.vocabulary import RATE, WORDS, words
from .nv_assets import PUBLIC, GROUPS
from .nv_transfer import BASE, PARTS, download, members, verify, rolling_members

PLAN = BASE / "selection.json"
SEED = 37119
NEAR = set(
    """beach beet beat beaches pitch ditch switch rich bridge witch bit bits batch badge
    dam dams damp dan dance dean darn den done dad damper damaged
    fork forks fox flock flocking funk funky freaking fake folk folks focus fog duck ducks ducking
    shut shed shade shoe she sheet sheets ship shift share shin short shoot shirt shop sit chip
    castle hassle axle asphalt actual awesome also soul apple hole whole""".split()
)
RELATED = re.compile(
    r"fuck|fuk|f[\W_]+ck|\bf[' -]?word|frick|shit|\bs[\W_]+t\b|sh[\W_]+t|bullsh|bitch|biatch|ass[ -]?hol|arsehol|\ba[ -]hole|damn|[\*#@]|\b(?:bleep|f|effing|eff|effin|fing|fck|sht|beep)\b",
    re.I,
)
DOC = re.compile(r"MSP-PODCAST_\d{4}")
ENTRY = re.compile(r"(?:\./)?part_(\d+)/(MSP-PODCAST_\d{4})/\2_(\d+)\.wav")


def key(row):
    return f"{row['doc']}_{row['part']}"


def path_for(row):
    return BASE / "raw" / row["doc"] / (key(row) + ".wav")


def targets(tokens):
    return [w for w in tokens if w in WORDS]


def classify(text, tokens):
    if targets(tokens):
        return "target"
    if not tokens or RELATED.search(text):
        return None
    return "confusable" if NEAR.intersection(tokens) else "ordinary"


def read_rows():
    with (PUBLIC / "audio_license.csv").open() as stream:
        pairs = [(r[0].strip(), r[1].strip().lower()) for r in list(csv.reader(stream))[1:] if r]
        licenses = dict(pairs)
        if len(licenses) != len(pairs):
            raise ValueError("Duplicate audio tags")
    with (
        tarfile.open(PUBLIC / "annotations.tar.gz", "r:gz") as archive,
        io.TextIOWrapper(archive.extractfile(archive.next()), encoding="utf-8-sig") as source,
    ):
        for r in csv.DictReader(source):
            doc = r["Document"]
            if licenses.get(doc) != "cc-by":
                continue
            if not DOC.fullmatch(doc):
                raise ValueError("Unexpected source ID")
            text = r["text"].replace("’", "'")
            tokens = words(text)
            kind = classify(text, tokens)
            duration = round(float(r["end"]) - float(r["start"]), 5)
            if not kind or (kind != "target" and not 1.0 <= duration <= 12.0):
                continue
            yield dict(
                doc=doc,
                part=int(r["Part Number"]),
                start=float(r["start"]),
                duration=duration,
                kind=kind,
                text=" ".join(tokens) if kind == "target" else "",
            )


def assign_groups(groups, hits):
    """Choose a stratified partition using only transcription counts.

    Reserve evaluation for recordings covered by the external ID index.
    The very large connected component is kept intact in training.
    """
    keys = sorted(set(groups.values()))
    counts = defaultdict(Counter)
    for doc, values in hits.items():
        if doc in groups:
            counts[groups[doc]].update(values)
            counts[groups[doc]]["docs"] += 1
    biggest = max(keys, key=lambda k: sum(counts[k].values()))
    eligible = [k for k in keys if k != biggest and counts[k]]
    desired = {"dev": (785, 112), "test": (910, 128)}
    rng = random.Random(SEED)
    total = sum((counts[k] for k in eligible), Counter())
    n = sum(total[w] for w in WORDS)
    goals = {
        s: {w: amount * total[w] / n for w in WORDS} | {"docs": docs, "all": amount}
        for s, (amount, docs) in desired.items()
    }
    best = float("inf")
    for _ in range(3200):
        rng.shuffle(eligible)
        ix = 0
        trial = {}
        score = 0.0
        for s, goal in goals.items():
            stats = Counter()
            size = 0
            while ix < len(eligible) and size < goal["all"] - 5:
                k = eligible[ix]
                trial[k] = s
                ix += 1
                stats.update(counts[k])
                size += sum(counts[k][w] for w in WORDS)
            stats["all"] = size
            score += sum(
                ((stats[w] - val) / max(1, val)) ** 2 * (5 if w == "all" else 1)
                for w, val in goal.items()
            )
        if score < best:
            best = score
            assignments = trial
    # Reserve clean-only groups too. Never distribute the same component.
    for k in keys:
        if not counts[k]:
            assignments[k] = rng.choices(["train", "dev", "test"], [0.25, 0.35, 0.4])[0]
    return {k: assignments.get(k, "train") for k in keys}


def stats(rows):
    data = {}
    for s in ("train", "dev", "test"):
        part = [r for r in rows if r["split"] == s]
        part_hits = [r for r in part if r["kind"] == "target"]
        counts = Counter(w for r in part_hits for w in targets(r["text"].split()))
        data[s] = dict(
            clips=len(part),
            docs=len(set(r["doc"] for r in part)),
            linked_docs=len(set(r["doc"] for r in part if r["linked"])),
            positive_docs=len(set(r["doc"] for r in part_hits)),
            positive_groups=len(set(r["group"] for r in part_hits)),
            by_kind=Counter(r["kind"] for r in part),
            words=counts,
            hits=sum(counts.values()),
            hours={
                k: round(sum(r["duration"] for r in part if r["kind"] == k) / 3600, 3)
                for k in ("target", "ordinary", "confusable")
            },
        )
    return data


def select():
    groups = json.loads(GROUPS.read_text())
    sets = defaultdict(lambda: defaultdict(list))
    hits = defaultdict(Counter)
    for r in read_rows():
        sets[r["doc"]][r["kind"]].append(r)
        if r["kind"] == "target":
            hits[r["doc"]].update(targets(r["text"].split()))
    if sum(sum(c.values()) for c in hits.values()) != 10563:
        raise ValueError("Target inventory differs from the audited source")
    assignments = assign_groups(groups, hits)
    sampled = []
    rng = random.Random(SEED)
    quota = {"train": 150, "dev": 155, "test": 180}
    docs = sorted(sets)
    rng.shuffle(docs)
    for doc in docs:
        group = groups.get(doc, doc)
        split = assignments.get(group, "train")
        bins = sets[doc]
        if doc not in hits:
            if quota[split] <= 0 or len(bins["ordinary"]) + len(bins["confusable"]) < 16:
                continue
            quota[split] -= 1
        train = split == "train"
        # Match the acoustic environment of the target examples. Additional
        # ordinary controls from recordings with zero transcript hits.
        ordinary = (16 if train else 46) if doc in hits else (16 if train else 24)
        confusable = 6 if train else 9
        controls = bins["ordinary"] + bins["confusable"]
        # Include all eligible words in the random sample. The separate
        # diagnostic then oversamples near misses from the remaining pool.
        random_rows = rng.sample(controls, min(ordinary, len(controls)))
        used = {key(r) for r in random_rows}
        extra = [r for r in bins["confusable"] if key(r) not in used]
        chosen = (
            bins["target"]
            + [r | {"kind": "ordinary"} for r in random_rows]
            + rng.sample(extra, min(confusable, len(extra)))
        )
        for r in chosen:
            sampled.append(r | dict(split=split, group=group, linked=doc in groups, paired=doc in hits))
    sampled.sort(key=lambda r: (r["doc"], r["part"]))
    if len(set(map(key, sampled))) != len(sampled):
        raise ValueError("Duplicate recording/part key")
    summary = stats(sampled)
    body = json.dumps(dict(seed=SEED, stats=summary, rows=sampled), separators=(",", ":")) + "\n"
    BASE.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and PLAN.read_text() != body and any(BASE.glob("part-*.json")):
        raise ValueError("Archive imports in this directory belong to a different selection")
    PLAN.write_text(body)
    print(json.dumps(summary, indent=2))
    print("Plan SHA256", digest(PLAN))


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_wave(raw, expected):
    with wave.open(io.BytesIO(raw), "rb") as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getcomptype()) != (
            1,
            RATE,
            2,
            "NONE",
        ):
            raise ValueError("Unexpected format")
        size = w.getnframes()
        pcm = w.readframes(size)
    if size <= 0 or len(pcm) != size * 2:
        raise ValueError("Truncated waveform")
    seconds = size / RATE
    return dict(
        sha256=hashlib.sha256(pcm).hexdigest(),
        seconds=seconds,
        duration_ok=abs(seconds - expected) <= 0.031,
    )


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    partial = path.with_suffix(".pending")
    partial.write_bytes(data)
    partial.replace(path)


def part_file(index):
    return BASE / f"part-{index}.json"


def import_part(index, fetch=False, workers=3, rolling=False):
    dest = part_file(index)
    plan_sha = digest(PLAN)
    selected = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    if dest.exists():
        prior = json.loads(dest.read_text())
        if prior["plan"] != plan_sha or prior["source"] != PARTS[index][1]:
            raise ValueError("Inputs changed, refusing to mix datasets")
        for r in prior["rows"]:
            if r != inspect_wave(
                path_for(selected[r["key"]]).read_bytes(),
                selected[r["key"]]["duration"],
            ) | {"key": r["key"]}:
                raise ValueError("Changed local clip " + r["key"])
        print("Verified existing selection", index, len(prior["rows"]), flush=True)
    else:
        if not rolling:
            if fetch:
                download(index, workers)
            else:
                verify(index)
        rows = []
        seen = set()
        scanned = 0
        # Streaming decodes into a private directory. Only publish if the whole
        # compressed archive matches the pinned digest and the counts check out.
        with (
            tempfile.TemporaryDirectory(dir=BASE, prefix="verify-")
            if rolling
            else contextlib.nullcontext()
        ) as temp:
            with rolling_members(index, workers) if rolling else members(index) as archive:
                for m in archive:
                    if not m.isfile() or not m.name.endswith(".wav"):
                        continue
                    match = ENTRY.fullmatch(m.name)
                    if not match or int(match.group(1)) != index:
                        raise ValueError("Unexpected speech archive member " + repr(m.name[:100]))
                    scanned += 1
                    k = f"{match.group(2)}_{int(match.group(3))}"
                    if k not in selected:
                        continue
                    if k in seen or m.size > 4 * 2**20:
                        raise ValueError(f"Duplicate or oversized member: {k}")
                    seen.add(k)
                    row = selected[k]
                    raw = archive.extractfile(m).read()
                    detail = inspect_wave(raw, row["duration"])
                    save(Path(temp) / (k + ".wav") if rolling else path_for(row), raw)
                    rows.append({"key": k} | detail)
                    if len(rows) % 2000 == 0:
                        print("Selected", index, len(rows), "from", scanned, flush=True)
            bad = sum(not r["duration_ok"] for r in rows)
            if not rows or bad > max(20, len(rows) * 0.01):
                raise ValueError(f"Unreliable correspondence: {bad} out of {len(rows)}")
            if rolling:
                for r in rows:
                    file = path_for(selected[r["key"]])
                    file.parent.mkdir(exist_ok=True, parents=True)
                    (Path(temp) / file.name).replace(file)
        save(
            dest,
            (
                json.dumps(
                    dict(
                        plan=plan_sha,
                        source=PARTS[index][1],
                        scanned=scanned,
                        rows=rows,
                    )
                )
                + "\n"
            ).encode(),
        )
        print(
            "Imported",
            index,
            len(rows),
            "of",
            scanned,
            "duration flags",
            bad,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select")
    imp = sub.add_parser("import")
    imp.add_argument("parts", type=int, nargs="+", choices=range(len(PARTS)))
    transfer = imp.add_mutually_exclusive_group()
    transfer.add_argument("--download", action="store_true")
    transfer.add_argument(
        "--rolling",
        action="store_true",
        help="Overlap download and decoding, retain ranges and verify before publishing",
    )
    imp.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.command == "select":
        select()
    else:
        for i in args.parts:
            import_part(i, args.download, args.workers, args.rolling)


if __name__ == "__main__":
    main()
