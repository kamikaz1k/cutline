"""E01 sampling uses licenses and transcripts only. No model scores enter selection."""

import argparse
import csv
import io
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import words
from scripts.nv_assets import GROUPS, PUBLIC
from scripts.nv_select import ENTRY, PLAN, classify, inspect_wave, key, save, targets
from scripts.nv_transfer import BASE, PARTS, members, verify

from .shared import ROOT, digest, read, write

OUT = ROOT / "fresh" / "podcasts"
PLAN_FILE = OUT / "plan.json"
PLAN_DIGEST = "423ebd1eb20dd3e4e8a6ea0beed9ad59fadfb46c1b16c21c8d0eb49720ed5929"
PARTS_USED = (1, 3, 6)


def sample():
    assert digest(PLAN) == PLAN_DIGEST
    OUT.mkdir(exist_ok=True, parents=True)
    groups = read(GROUPS)
    used = {r["doc"] for r in read(PLAN)["rows"]}
    blocked = {groups.get(doc) for doc in used}
    with (PUBLIC / "audio_license.csv").open() as fp:
        licenses = {r[0].strip(): r[1].strip().lower() for r in list(csv.reader(fp))[1:] if r}
    pool = []
    with tarfile.open(PUBLIC / "annotations.tar.gz", "r:gz") as tar, io.TextIOWrapper(
            tar.extractfile(tar.next()), encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            doc = item["Document"]
            tag = licenses.get(doc)
            if doc in used or tag not in ("public domain", "cc-by"):
                continue
            group = groups.get(doc)
            if group is not None and group in blocked:
                continue
            ts = words(item["text"].replace("’", "'"))
            kind = classify(item["text"], ts)
            duration = round(float(item["end"]) - float(item["start"]), 5)
            if kind is None or (kind != "target" and (group is None or not 1 <= duration <= 12)):
                continue
            if kind == "target":
                assert tag == "public domain"
            pool.append(dict(doc=doc, part=int(item["Part Number"]), group=group, tag=tag,
                             kind=kind, text=" ".join(ts) if kind=="target" else "",
                             duration=duration, start=float(item["start"])))
    # Stable cap per recording prevents a long episode from dominating the controls.
    rng = np.random.default_rng(270410)
    budget = Counter()
    rows = []
    for i in rng.permutation(len(pool)):
        r = pool[i]
        label = (r["doc"], r["kind"])
        if r["kind"] != "target" and budget[label] >= (80 if r["kind"]=="ordinary" else 60):
            continue
        budget[label] += 1
        rows.append(r)
    count = Counter()
    for r in rows:
        if r["kind"] == "target":
            count["linked" if r["group"] else "unknown"] += len(targets(r["text"].split()))
    assert count == {"linked": 22, "unknown": 77}
    doc = dict(source=PLAN_DIGEST, groups=digest(GROUPS), annotations=digest(PUBLIC/"annotations.tar.gz"),
               licenses=digest(PUBLIC/"audio_license.csv"), rows=sorted(rows, key=key))
    if PLAN_FILE.exists():
        assert read(PLAN_FILE) == doc
    else:
        write(PLAN_FILE, doc)
    print(count, Counter(r["kind"] for r in rows), digest(PLAN_FILE))


def collect(index):
    assert index in PARTS_USED
    desired = {key(r): r for r in read(PLAN_FILE)["rows"]}
    out = OUT / f"part-{index}.json"
    if out.exists():
        rec = read(out)
        assert rec["plan"] == digest(PLAN_FILE) and rec["archive"] == PARTS[index][1]
        for r in rec["clips"]:
            assert inspect_wave(Path(r["path"]).read_bytes(), r["duration"])["sha256"] == r["sha256"]
        print("Reused", index, len(rec["clips"]))
        return
    verify(index)
    seen = {x["sha256"] for i in range(len(PARTS)) for x in read(BASE/f"part-{i}.json")["rows"]}
    clips = []
    skipped = Counter()
    print("Verified archive", index)
    with members(index) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".wav"):
                continue
            match = ENTRY.fullmatch(m.name)
            assert match and int(match.group(1)) == index
            identity = f"{match.group(2)}_{int(match.group(3))}"
            if identity not in desired:
                continue
            r = desired.pop(identity)
            assert m.size <= 4 * 2**20
            raw = tar.extractfile(m).read()
            info = inspect_wave(raw, r["duration"])
            if not info["duration_ok"] or info["sha256"] in seen:
                skipped["time" if not info["duration_ok"] else "duplicate"] += 1
                continue
            seen.add(info["sha256"])
            path = OUT / "audio" / (identity + ".wav")
            if not path.exists():
                save(path, raw)
            assert path.read_bytes() == raw
            clips.append(dict(r, **info, id=identity, path=str(path), samples=round(16000*info["seconds"])))
    report = dict(plan=digest(PLAN_FILE), archive=PARTS[index][1], skipped=skipped, clips=clips)
    write(out, report)
    print(index, len(clips), "clips", skipped, Counter(r["kind"] for r in clips),
          sum(len(targets(r["text"].split())) for r in clips), "targets")


def selected(indices=PARTS_USED):
    seen = set()
    sources = []
    files = {}
    for index in indices:
        p = OUT / f"part-{index}.json"
        doc = read(p)
        files[str(index)] = digest(p)
        assert doc["archive"] == PARTS[index][1] and doc["plan"] == digest(PLAN_FILE)
        for row in doc["clips"]:
            if row["sha256"] not in seen:
                seen.add(row["sha256"])
                sources.append(row)
    return sorted(sources,key=lambda x: x["id"]), files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*", type=int)
    args = parser.parse_args()
    if not args.parts:
        sample()
    for k in args.parts:
        collect(k)
