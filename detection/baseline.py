"""Re-score every restored control with the frozen small detector and six acoustic views."""

from pathlib import Path
import json
import torch

from matchbox.data import records, example
from matchbox.evaluate import detect, dense_probs
from matchbox.model import restore
from matchbox.stream import Policy
from matchbox.selection import development_predictions
from .corpus import ORIGINAL, ROOT, audio, dataset, digest, write

models = Path("models/matchbox")
work = ORIGINAL.parent / "naturalvoices"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    selected = json.loads((work / "validation/selection.json").read_text())["preview"]
    path = models / (selected["model"] + ".pt")
    if digest(path) != selected["sha256"]:
        raise ValueError("Unexpected model")
    net, front, right = restore(path, selected["views"])
    settings = Policy(**selected["policy"])

    def events(p):
        return [[e.label, e.seen_ms] for e in detect(p, right, settings)]

    for split in ("dev", "test"):
        data = dataset(split)
        existing = {}
        if split == "dev":
            original = list(records(ORIGINAL, "dev"))
            cache = work / "validation" / path.stem / "podcast.npz"
            for r, p in development_predictions(
                original, cache, path, net, front, right, workers=1
            ):
                existing[r["path"].stem] = events(p)
        else:
            result = json.loads((work / "evaluation/results.json").read_text())
            if (
                result["selection"] != digest(work / "validation/selection.json")
                or result["results"]["candidate"]["policy"] != selected["policy"]
            ):
                raise ValueError("Different final detector")
            cases = json.loads((work / "evaluation/candidate-cases.json").read_text())
            existing = {r["id"]: [] for r in data if r["kind"] != "confusable" and r["original"]}
            for row in cases:
                if row["clip"] not in existing:
                    raise ValueError("Unexpected reference clip")
                existing[row["clip"]] = [[e["label"], e["seen_ms"]] for e in row["events"]]
            if sum(map(len, existing.values())) != result["results"]["candidate"]["triggers"]:
                raise ValueError("Traces missing")
        output = []
        print(split, len(data), "cached", len(existing), flush=True)
        for r in data:
            hits = existing.get(r["id"])
            if hits is None:
                x = example({"events": []}, front, right, audio(r))[0]
                hits = events(dense_probs(x, net))
            output.append(dict(id=r["id"], early=hits))
        write(ROOT / ("matchbox-" + split + ".json"), output)
        print(split, sum(len(r["early"]) for r in output), "triggers", flush=True)


if __name__ == "__main__":
    main()
