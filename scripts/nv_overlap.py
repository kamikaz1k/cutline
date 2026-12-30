"""Audit identical audio and duplicate episode annotations before scoring."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import tarfile

from .nv_assets import PUBLIC
from .nv_dataset import audio_links
from .nv_label import input_rows
from .nv_select import PLAN, digest, key, save
from .nv_transfer import BASE, PARTS


def audit():
    plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    sha = digest(PLAN)
    rows = [r for i in range(len(PARTS)) for r in input_rows(i, plan, sha)]
    groups, excluded = audio_links(rows)
    by_pcm = defaultdict(list)
    for row in rows:
        by_pcm[row["sha256"]].append(row)
    copies = [rs for rs in by_pcm.values() if len(rs) > 1]
    cross = [rs for rs in copies if len({r["split"] for r in rs}) > 1]
    other = [rs[0] for rs in by_pcm.values() if len(rs) == 1 and rs[0]["group"] in excluded]
    shared = Counter(tuple(sorted({r["doc"] for r in rs})) for rs in copies)
    docs = {r["doc"] for r in rows}
    annotations = {d: hashlib.sha256() for d in docs}
    counts = Counter()
    long = defaultdict(set)
    with (
        tarfile.open(PUBLIC / "annotations.tar.gz") as archive,
        io.TextIOWrapper(archive.extractfile(archive.next()), encoding="utf-8-sig") as text,
    ):
        for record in csv.DictReader(text):
            doc = record["Document"]
            if doc not in docs:
                continue
            values = (record["start"], record["end"], record["text"].strip().lower())
            payload = json.dumps(values, separators=(",", ":")).encode()
            annotations[doc].update(payload)
            counts[doc] += 1
            if len(values[-1]) > 35:
                long[hashlib.sha256(payload).digest()].add(doc)
    if counts.keys() != docs:
        raise ValueError("Missing episode annotations")
    matches = Counter(tuple(sorted(v)) for v in long.values() if len(v) > 1)
    complete = Counter(value.digest() for value in annotations.values())
    multiple = {pair for pair, n in matches.items() if n >= 3}
    return dict(
        plan_sha256=sha,
        selected_clips=len(rows),
        unique_pcm=len(by_pcm),
        unique_documents=len(docs),
        repeated_pcm=len(copies),
        max_multiplicity=max(map(len, by_pcm.values())),
        cross_split_pcm=len(cross),
        cross_split_rows=Counter(r["split"] for rs in cross for r in rs),
        cross_split_targets=Counter(r["split"] for rs in cross for r in rs if r["kind"] == "target"),
        before_groups=len(groups),
        joined_groups=len(set(groups.values())),
        withheld_dev_groups=len(excluded),
        withheld_dev_unique_rows=Counter(r["kind"] for r in other),
        shared_pcm_document_sets=len(shared),
        sets_with_three_matching_long_rows=len(multiple),
        additional_text_links=len(multiple - set(shared)),
        acoustic_links_without_text_support=len(set(shared) - multiple),
        exact_annotation_matches=sum(n > 1 for n in complete.values()),
    )


if __name__ == "__main__":
    result = audit()
    save(BASE / "overlap.json", (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))
