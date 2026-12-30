"""Verify cached source tags for the exact partitions. No media or IDs are exported."""

import csv
from collections import Counter

from scripts.nv_assets import PUBLIC

from ..nemotune.prepare import inputs
from ..nemotune.shared import WEIGHTS
from .artifacts import LOCK, locked
from .paths import MODEL_SHA, OUT, digest, read, write

TAGS = PUBLIC / "audio_license.csv"


def tags(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        it = csv.reader(src)
        assert [k.strip() for k in next(it)] == ["file", "license"]
        pairs = [(key.strip(), tag.strip().lower()) for key, tag in it if key.strip()]
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated recording tag")
    return result


def main():
    locked()
    data = read(OUT / "audit.json")["samples"]
    licenses = tags(TAGS)
    groups = {}
    seen = set()
    for split in ("train", "dev", "test"):
        rows = inputs(split)
        docs = {r["recording"] for r in rows}
        assert not seen.intersection(docs)
        assert len(rows) == data[split]["clips"] and len(docs) == data["recording"][split]
        seen.update(docs)
        tagged = Counter(licenses.get(x, "unlisted") for x in docs)
        events = [t for r in rows for t, _ in r["times"]]
        assert len(events) == data[split]["timed"]
        groups[split] = {
            "clips": len(rows),
            "recordings": len(docs),
            "sourceTags": dict(tagged),
            "onsets": len(events),
            "onGrid80": sum(t % 80 == 0 for t in events),
        }
        print(split, groups[split])
    card = WEIGHTS.parent / "README.md"
    assert digest(WEIGHTS) == MODEL_SHA
    local = next(
        line.split(":", 1)[1].strip()
        for line in card.read_text().splitlines()
        if line.startswith("license_name:")
    )
    print("Local base metadata", local)
    write(
        OUT / "provenance.json",
        {
            "lock": digest(LOCK),
            "base": MODEL_SHA,
            "card": digest(card),
            "modelTag": local,
            "table": digest(TAGS),
            "partitions": groups,
        },
    )


if __name__ == "__main__":
    main()
