"""Early smoke run with only the first N fully checked training examples."""

import argparse
import json
from .nv_dataset import manifest_row, disposition, summarize
from .nv_label import input_rows
from .nv_select import PLAN, digest, key, save
from .nv_transfer import BASE


def prepare(n):
    folder = BASE.parent / "podcast-pilot"
    out = folder / "train/index.jsonl"
    plan = {key(r): r for r in json.loads(PLAN.read_text())["rows"]}
    frozen = digest(PLAN)
    rows = {key(r): r for r in input_rows(5, plan, frozen)}
    kept = []
    seen = set()
    with (BASE / "labels-5.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            entry = json.loads(line)
            row = rows[entry["key"]]
            if row["split"] != "train" or entry["sha256"] in seen:
                continue
            if entry["plan"] != frozen or entry["sha256"] != row["sha256"]:
                raise ValueError("Stale pilot labels")
            if disposition(row, entry) != "accepted":
                continue
            seen.add(entry["sha256"])
            kept.append(manifest_row(row, entry, folder))
            if len(kept) >= n:
                break
    if len(kept) != n:
        raise ValueError(f"Only {len(kept)} accepted labels so far")
    body = "".join(json.dumps(r) + "\n" for r in kept).encode()
    if out.exists() and out.read_bytes() != body:
        raise ValueError("Keep the original pilot separate")
    save(out, body)
    stats = summarize(kept)
    save(folder / "audit.json", (json.dumps(stats, indent=2) + "\n").encode())
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=1800)
    prepare(p.parse_args().count)
