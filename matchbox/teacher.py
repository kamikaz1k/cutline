"""Optional training-only speech supervision. Cache short character targets.

The ASR network never runs during redaction. Use its greedy character spikes,
expanded over a small neighborhood, to teach speech discrimination even in
clean clips. Lookahead used here produces training labels only.
"""

import argparse
import math
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .corpora import Aligner, BASE
from .data import read, records


def character_frames(ids, count):
    y = np.zeros(count, np.uint8)
    # Wav2Vec2 emits a logit every 20 ms, starting near +12.5 ms.
    positions = 1 + 2 * np.flatnonzero(ids)
    positions = positions[positions < count]
    if len(positions):
        y[positions] = ids[(positions - 1) // 2]
        dist, nearest = distance_transform_edt(y == 0, return_indices=True)
        y = np.where(dist <= 4, y[nearest[0]], 0)
    return y


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sets", nargs="+", default=["libri", "cv-adapt", "kokoro", "voice-training"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = Aligner(args.device).model
    start = time.monotonic()
    for name in args.sets:
        root = BASE / name
        dataset = sorted(records(root, "train"), key=lambda r: r["seconds"])
        if not dataset:
            raise ValueError(f"Missing training data {root}")
        output = root / "characters.npz"
        if output.exists():
            with np.load(output) as data:
                if len(data.files) == len(dataset):
                    continue
        labels = {}
        for i in range(0, len(dataset), args.batch):
            group = dataset[i : i + args.batch]
            waves = [read(r["path"]) for r in group]
            # Group clips of similar length to bound padding. These labels
            # are auxiliary only and never used to score test examples.
            width = math.ceil(max(map(len, waves)) / 3200) * 3200
            batch = np.zeros((len(group), width), np.float32)
            for j, w in enumerate(waves):
                batch[j, : len(w)] = w
            lengths = torch.tensor(list(map(len, waves)), device=args.device)
            logits, valid = model(torch.from_numpy(batch).to(args.device), lengths)
            predicted = logits.argmax(-1).cpu().numpy()
            for r, x, ids, n in zip(group, waves, predicted, valid.cpu()):
                labels[r["path"].stem] = character_frames(ids[: int(n)], math.ceil(len(x) / 160))
            if i % 320 == 0:
                print(name, i, len(dataset), "elapsed", round(time.monotonic() - start, 1), flush=True)
        np.savez_compressed(output, **labels)
        nonblank = sum(np.count_nonzero(a) for a in labels.values()) / sum(
            len(a) for a in labels.values()
        )
        print(name, "complete", round(nonblank, 3), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
