"""How much of the literal lead-in is already visible at annotated word onset?

Replay only the frozen decoder over the prior development feature cache on CPU.
The saved result contains counts only. This tests availability, not prediction.
"""

from collections import Counter
import json

import numpy as np

from matchbox.vocabulary import LABEL, words
from scripts.nv_select import PLAN, key, targets
from .corpus import ROOT, MODEL, digest, write
from .score import predictions, output_path
from .states import Features
from .tokens import recognize


def prior_words(ids, vocab, cutoff_ms):
    """Include the visible partial spelling. Never look at tokens after the cutoff."""
    parts = []
    for frame, i in ids:
        if 20 + 80 * frame > cutoff_ms:
            break
        parts.append(vocab[i])
    return words("".join(parts).replace("’", "'"))


def visibility(tokens, times, ids, vocab, margin=0):
    positions = [i for i, t in enumerate(tokens) if t in LABEL]
    out = Counter()
    for i, (onset, _) in zip(positions, times, strict=True):
        visible = prior_words(ids, vocab, onset - margin)
        out.update(targets=1, any_text=int(bool(visible)))
        for n in (1, 2, 3):
            if i >= n:
                preceding = tokens[i - n : i]
                hit = preceding == visible[-n:]
                out[f"eligible_{n}"] += 1
                out[f"ready_{n}"] += int(hit)
                if n == 2 and preceding == ["what", "the"]:
                    out["probe"] += 1
                    out["probe_ready"] += int(hit)
        # Describe how far behind the transcript tail is when an exact pair
        # exists. Repeated phrases go to the latest possible match.
        if i >= 2:
            offset = next(
                (
                    lag
                    for lag in range(min(5, i - 1))
                    if tokens[i - 2 - lag : i - lag] == visible[-2:]
                ),
                "unmatched",
            )
            out[f"last_pair_lag_{offset}"] += 1
    return out


def rows_of_states(data):
    for j, (_, lengths, offset) in enumerate(data.shards):
        rows = data.rows[offset : offset + len(lengths)]
        keep = [i for i, row in enumerate(rows) if row["times"]]
        if not keep:
            continue
        q, scale = data.read(j)
        starts = np.cumsum(lengths) - lengths
        for first in range(0, len(keep), 16):
            indices = keep[first : first + 16]
            frames = [int(lengths[i]) for i in indices]
            x = np.zeros((len(indices), max(frames), 1024), dtype=np.float16)
            for b, i in enumerate(indices):
                window = slice(starts[i], starts[i] + lengths[i])
                x[b, : lengths[i]] = q[window, 1].astype(np.float32) * scale[window, 1]
            yield [rows[i] for i in indices], x, frames


def main():
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from . import nemotron

    data = Features("dev")
    original = predictions(output_path("dev", "nemo80"), "early")
    source = json.loads((data.src / "inputs.json").read_text())
    if digest(MODEL / "model.safetensors") != source["model_sha256"]:
        raise ValueError("Different model weights")
    transcripts = {
        key(r): r["text"].split()
        for r in json.loads(PLAN.read_text())["rows"]
        if r["split"] == "dev" and r["kind"] == "target"
    }
    counts = {0: Counter(), 80: Counter()}
    check = Counter()
    net = nemotron.load()
    decoder = nemotron.Greedy(net)
    if mx.default_device() != mx.cpu:
        raise ValueError("CPU decoder expected")
    for rows, x, lengths in rows_of_states(data):
        encoded = net.apply_prompt(mx.array(x), "en-US")
        batch, _ = decoder(encoded, lengths)
        for row, ids, frames in zip(rows, batch, lengths, strict=True):
            tokens = transcripts[row["id"]]
            if targets(tokens) != row["words"]:
                raise ValueError("Transcript mismatch")
            event = recognize(ids, decoder.vocab, frames, 1)["early"]
            saved = original[row["id"]]
            check.update(
                clips=1,
                exact=int(saved == event),
                same_classes=int([c for c, t in saved] == [c for c, t in event]),
            )
            for margin, dest in counts.items():
                dest.update(visibility(tokens, row["times"], ids, decoder.vocab, margin))
    if counts[0]["targets"] != sum(len(r["times"]) for r in data.rows):
        raise ValueError("Incomplete diagnostic")
    result = dict(
        source=source,
        selection_sha256=digest(PLAN),
        cached_target_agreement=check,
        at_onset=counts[0],
        one_step_earlier=counts[80],
    )
    write(ROOT / "prior-text-dev.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
