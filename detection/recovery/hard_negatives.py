"""Rank real training controls for listening review. Never change labels or fit weights."""

import csv
import hashlib
import io
import itertools
import json
import tarfile
from collections import Counter, defaultdict

import numpy as np

from matchbox.vocabulary import CLASSES, words
from scripts.nv_assets import PUBLIC
from scripts.nv_select import classify

from ..bird_cache import directory, layout, read_source
from ..bird_data import manifest
from ..bird_folds import DEST
from ..bird_io import digest, read
from ..earlybird_corpus import write
from .common import OUT
from .pack import validate
from .predict import work


def peak(m, phase, samples):
    """Pick one early candidate per clock, ignoring artificial end padding."""
    tick = np.arange(len(m)) * 80 + phase
    valid = tick * 16 <= samples
    if not valid.any():
        return None
    x = m[valid].astype("f")
    early = (x[:, 0] + x[:, 6]) * 0.5
    mid = (x[:, 1] + x[:, 7]) * 0.5
    margins = np.maximum(early, mid)
    i, j = np.unravel_index(np.argmax(margins), margins.shape)
    return {
        "label": int(j + 1),
        "margin": float(margins[i, j]),
        "tick": int(tick[i]),
        "phase": int(phase),
        "early": bool(early[i, j] >= mid[i, j]),
    }


def rank(marked, count=16):
    """Balance folds, control groups and classes, then cap the influence of each show."""
    pools = defaultdict(list)
    for row in marked:
        if row["split"] != "train" or row["kind"] not in ("ordinary", "confusable"):
            raise ValueError("Only negative training clips may be ranked")
        pools[(row["fold"], row["kind"], row["class"])].append(row)
    out = []
    for name, group in sorted(pools.items()):
        by_show = Counter()
        kept = 0
        for r in sorted(group, key=lambda r: (-r["best"]["margin"], r["id"])):
            if by_show[r["recording"]] >= 2:
                continue
            out.append(r)
            by_show[r["recording"]] += 1
            kept += 1
            if kept == count:
                break
    return sorted(out, key=lambda r: (-r["best"]["margin"], r["id"]))


def input_order():
    rows = manifest("train")
    lookup = {r["id"]: r for r in rows}
    lineage = read(OUT / "lineage-local.json")
    train = OUT / "train/index.json"
    meta = read(train)
    assert lineage["folds"] == digest(DEST)
    assert read(OUT / "training.json")["index"] == digest(train)
    assert (
        meta["signature"]
        == hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()
    )
    views = {}
    for view in ("main", "shift"):
        assert lineage[view] == read_source("train", view)
        plan = layout(rows, view)
        assert len(plan) == 500
        for i, part in enumerate(plan):
            state = read(directory("train", view) / f"taps-{i:04d}.json")
            assert part["rows"] == state["rows"]
        views[view] = [record for p in plan for record in p["rows"]]
    assert all(
        a[:2] == b[:2] and a[2] == 20 for a, b in zip(views["main"], views["shift"], strict=True)
    )
    order = [lookup.pop(i) for i, n, p in views["shift"]]
    assert not lookup and len(order) == meta["clips"]
    return order, validate(order), views["shift"]


def cooccurrence(controls, selected):
    """Aggregate word presence on train only. Do not assume that a word caused the peak."""
    source = PUBLIC / "annotations.tar.gz"
    members = {r["id"]: r["kind"] for r in controls}
    assert all(r["split"] == "train" for r in controls)
    pool = Counter(members.values())
    chosen = {r["id"]: r["class"] for r in selected}
    overall = defaultdict(Counter)
    hard = defaultdict(Counter)
    with (
        tarfile.open(source, "r:gz") as archive,
        io.TextIOWrapper(archive.extractfile(archive.next()), encoding="utf-8-sig") as f,
    ):
        for raw in csv.DictReader(f):
            name = raw["Document"] + "_" + str(int(raw["Part Number"]))
            if name not in members:
                continue
            group = members.pop(name)
            text = raw["text"].replace("’", "'")
            terms = words(text)
            # The main negative sample is random across both pools. The
            # additional challenge sample is exclusively drawn from near misses.
            bucket = classify(text, terms)
            assert bucket in ("ordinary", "confusable")
            if group == "confusable":
                assert bucket == "confusable"
            tokens = set(terms) | {x + " " + y for x, y in itertools.pairwise(terms)}
            overall[group].update(tokens)
            if name in chosen:
                hard[chosen[name], group].update(tokens)
    assert not members
    report = {}
    for (target, group), freq in sorted(hard.items()):
        n = sum(1 for r in selected if (r["class"], r["kind"]) == (target, group))
        result = []
        for term, hits in freq.items():
            if hits < 4:
                continue
            total = overall[group][term]
            ratio = (hits / n) / (total / pool[group])
            result.append({"term": term, "selected": hits, "all": total, "ratio": round(ratio, 2)})
        report.setdefault(target, {})[group] = {
            "clips": n,
            "pool": pool[group],
            "terms": sorted(result, key=lambda x: (-x["ratio"], -x["selected"], x["term"]))[:8],
        }
    write(OUT / "training-cues.json", {"archive": digest(source), "summary": report})


def main():
    rows, folds, steps = input_order()
    path = work() / "out-of-fold.npy"
    sha = digest(path)
    assert (
        sha
        == read(path.with_name("local.json"))[path.name]
        == read(path.with_suffix(".json"))["sha256"]
    )
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    assert data.shape == (2, 1890124, 8, 5) and data.dtype == np.float16
    off = 0
    controls = []
    for row, fold, (ident, n, phase) in zip(rows, folds, steps, strict=True):
        assert ident == row["id"] and row["split"] == "train"
        block = data[:, off : off + n]
        off += n
        if row["kind"] == "target":
            continue
        assert not row["words"] and not row["times"] and row["kind"] in ("ordinary", "confusable")
        pair = [peak(block[k], p, row["samples"]) for k, p in enumerate([20, phase])]
        if None in pair:
            continue
        best, other = sorted(pair, key=lambda r: -r["margin"])
        match = other["label"] == best["label"] and abs(other["tick"] - best["tick"]) <= 160
        controls.append(
            {
                "id": ident,
                "sha256": row["sha256"],
                "split": "train",
                "fold": int(fold),
                "kind": row["kind"],
                "recording": row["recording"],
                "class": CLASSES[best["label"]],
                "best": best,
                "other": other,
                "consistent": match,
            }
        )
    assert off == len(data[0])
    selected = rank(controls)
    assert len({r["sha256"] for r in selected}) == len(selected)
    summary = {
        "eligible": len(controls),
        "shortlist": len(selected),
        "recordings": len({r["recording"] for r in selected}),
        "positiveScore": sum(r["best"]["margin"] > 0 for r in selected),
        "twoClocks": sum(r["consistent"] for r in selected),
        "classes": dict(Counter(r["class"] for r in selected)),
        "controls": dict(Counter(r["kind"] for r in selected)),
    }
    write(
        OUT / "training-review.json",
        {
            "purpose": "Candidates for listening review only. No labels changed.",
            "predictions": sha,
            "folds": digest(DEST),
            "summary": summary,
            "clips": selected,
        },
    )
    print(summary)
    cooccurrence(controls, selected)


if __name__ == "__main__":
    main()
