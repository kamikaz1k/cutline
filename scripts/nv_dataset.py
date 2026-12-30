"""Publish verified local manifests and an aggregate report. Audio stays in the raw cache."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from .nv_label import input_rows, read_labels
from .nv_select import PLAN, digest, key, part_file, path_for, targets, save
from .nv_transfer import BASE, PARTS

ROOT = BASE.parent / "podcast"


def disposition(row, label):
    if row["kind"] != "target":
        if label["asr"] or label["related"] or not label["nwords"]:
            return "disputed_control"
        return "accepted"
    if label["alignment_error"]:
        return "alignment_" + label["alignment_error"]
    if label["asr"] != targets(row["text"].split()):
        return "unconfirmed_training" if row["split"] == "train" else "accepted"
    return "accepted"


def manifest_row(r, label, folder):
    training = r["split"] == "train"
    positive = r["kind"] == "target"
    out = dict(
        source="NaturalVoices",
        audio=os.path.relpath(path_for(r), folder / r["split"]),
        sha256=r["sha256"],
        split=r["split"],
        speaker="nv-" + r["group"],
        recording=r["doc"],
        group_known=r["linked"],
        source_part=r["part"],
        utterance_start=r["start"],
        paired=r["paired"],
        kind=r["kind"],
        seconds=r["seconds"],
        events=label.get("events", []),
        agreement=label["asr"] == targets(r["text"].split()),
        alignment="Qwen3-ForcedAligner" if positive else None,
    )
    if positive:
        out["transcript_similarity"] = label["similarity"]
    if training and (not out["agreement"] or label.get("alignment_error")):
        raise ValueError("Unconfirmed training sample")
    return out


def assert_disjoint(entries):
    for field in ("sha256", "speaker", "recording"):
        assignment = {}
        for r in entries:
            if r["split"] != assignment.setdefault(r[field], r["split"]):
                raise ValueError(f"{field} shared between splits")
            if r["split"] != "train" and not r["group_known"]:
                raise ValueError("Unmapped evaluation group")


def audio_links(entries):
    """Close the recording graph under exact PCM equality, before ASR filtering."""
    parent, owners = {}, {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in entries:
        a = root(r["group"])
        b = root(owners.setdefault(r["sha256"], a))
        parent[max(a, b)] = min(a, b)
    cluster = {g: root(g) for g in parent}
    linked = defaultdict(set)
    split = {}
    for r in entries:
        g = r["group"]
        if r["split"] != split.setdefault(g, r["split"]):
            raise ValueError("Original group shared across splits")
        linked[cluster[g]].add(r["split"])
    conflicts = {k for k, v in linked.items() if len(v) > 1}
    if any(linked[k] != {"train", "dev"} for k in conflicts):
        raise ValueError("New test overlap requires review before publication")
    excluded = {g for g in parent if cluster[g] in conflicts and split[g] == "dev"}
    return cluster, excluded


def percentiles(values):
    return (
        {str(q): round(float(np.percentile(values, q)), 2) for q in (10, 50, 90, 95)}
        if values
        else {}
    )


def summarize(rows):
    words = Counter(e["word"] for r in rows for e in r["events"])
    pos = [r for r in rows if r["events"]]
    docs = Counter(r["recording"] for r in pos for _ in r["events"])
    return dict(
        utterances=len(rows),
        targets=sum(words.values()),
        per_word=words,
        asr_confirmed=sum(len(r["events"]) for r in pos if r["agreement"]),
        positive_utterance_similarity=percentiles([r["transcript_similarity"] for r in pos]),
        below_half_similarity=sum(r["transcript_similarity"] < 0.5 for r in pos),
        recordings=len({r["recording"] for r in rows}),
        target_recordings=len(docs),
        linked_target_recordings=len({r["recording"] for r in pos if r["group_known"]}),
        top_two_hits=sum(n for _, n in docs.most_common(2)),
        clean_from_matching_recordings=sum(
            not r["events"] and r["paired"] for r in rows
        ),
        by_kind=Counter(r["kind"] for r in rows),
        hours={
            kind: round(sum(r["seconds"] for r in rows if r["kind"] == kind) / 3600, 5)
            for kind in ("target", "ordinary", "confusable")
        },
        durations_ms=percentiles(
            [1000 * (e["end"] - e["start"]) for r in pos for e in r["events"]]
        ),
    )


def publish(parts, folder):
    plan_sha = digest(PLAN)
    plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    items = {}
    labels = {}
    clips = Counter()
    seen = defaultdict(set)
    report = dict(plan_sha256=plan_sha, parts=parts)
    for index in parts:
        rows = input_rows(index, plan, plan_sha)
        data = read_labels(index)
        if {r["key"] for r in rows} != data.keys():
            raise ValueError(f"Finish labeling part {index} before publishing")
        clips["archive_rows"] += len(json.loads(part_file(index).read_text())["rows"])
        for row in rows:
            k = key(row)
            if (
                k in items
                or data[k]["sha256"] != row["sha256"]
                or data[k]["plan"] != plan_sha
            ):
                raise ValueError("Stale, inconsistent or duplicate input")
            items[k] = row
            labels[k] = data[k]
            seen[row["sha256"]].add(row["split"])
    clips["duration_flags"] = clips["archive_rows"] - len(items)
    if len(parts) == len(PARTS):
        clips["missing"] = len(plan) - clips["archive_rows"]
        if clips["missing"]:
            raise ValueError(f"Unrecovered source rows: {clips['missing']}")
    kept = []
    marked = set()
    reasons = defaultdict(Counter)
    agreement = Counter()
    speech = defaultdict(Counter)
    similarities = defaultdict(list)
    deltas = defaultdict(list)
    excluded = []
    cluster, withheld = audio_links(items.values())
    report["audio_links"] = dict(
        input_groups=len(cluster),
        joined_groups=len(set(cluster.values())),
        development_groups_withheld=len(withheld),
        shared_pcm=sum(len(s) > 1 for s in seen.values()),
    )
    for k, row in sorted(items.items()):
        label = labels[k]
        split = row["split"]
        sha = row["sha256"]
        reason = disposition(row, label)
        if row["kind"] == "target":
            agreement["utterances"] += 1
            known = targets(row["text"].split())
            similarities[split].append(label["similarity"])
            speech[split].update(
                utterances=1,
                targets=len(known),
                identical_transcript=int(label["similarity"] == 1),
                agreed_sequence=int(known == label["asr"]),
                agreed_and_aligned=int(known == label["asr"] and bool(label["events"])),
            )
            if known == label["asr"]:
                agreement["asr_matches"] += 1
                for e, p in zip(label["events"], label["marks"]):
                    for field in ("start", "end"):
                        deltas[field].append((e[field] - p[field]) * 1000)
        if len(seen[sha]) > 1:
            reason = "cross_split_duplicate"
        elif row["group"] in withheld:
            if row["kind"] == "target":
                raise ValueError("Unexpected loss of a unique development positive")
            reason = "linked_control"
        elif sha in marked:
            reason = "repeat"
        reasons[split][reason] += 1
        if reason != "accepted":
            excluded.append(dict(key=k, split=split, reason=reason))
            continue
        marked.add(sha)
        kept.append(manifest_row(row | {"group": cluster[row["group"]]}, label, folder))
    assert_disjoint(kept)
    report.update(
        recovered=clips,
        asr=agreement,
        transcript_check={
            split: dict(counts, similarity_percentiles=percentiles(similarities[split]))
            for split, counts in speech.items()
        },
        alignment_ms={
            k: dict(
                n=len(v),
                signed_qwen_minus_parakeet=percentiles(v),
                absolute=percentiles(np.abs(v).tolist()),
            )
            for k, v in deltas.items()
        },
        dispositions=reasons,
        splits={},
    )
    for split in ("train", "dev", "test"):
        selected = [r for r in kept if r["split"] == split]
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in selected)
        out = folder / split / "index.jsonl"
        save(out, payload.encode())
        report["splits"][split] = summarize(selected) | {"manifest_sha256": digest(out)}
    save(
        folder / "excluded.jsonl",
        "".join(json.dumps(r) + "\n" for r in excluded).encode(),
    )
    save(folder / "audit.json", (json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts",
        nargs="+",
        type=int,
        choices=range(len(PARTS)),
        default=list(range(len(PARTS))),
    )
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.out.resolve() == ROOT.resolve() and set(args.parts) != set(
        range(len(PARTS))
    ):
        parser.error("Publish pilot subsets to a separate directory")
    publish(sorted(set(args.parts)), args.out)


if __name__ == "__main__":
    main()
