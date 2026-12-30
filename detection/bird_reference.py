"""Generate frozen encoder weights and independent reference taps from stock streaming code."""

import time

import numpy as np

from .bird_data import PILOT, WEIGHTS, manifest
from .earlybird_corpus import digest, pcm, write
from .earlybird_stream import REVISION, block_stream, load


def main():
    t0 = time.monotonic()
    model, _ = load()
    import torch
    from safetensors.torch import save_file

    weights = model.model.model.encoder
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    PILOT.mkdir(parents=True, exist_ok=True)
    dest = WEIGHTS / "encoder.safetensors"
    if not dest.exists():
        save_file(weights.state_dict(), str(dest))
    print("encoder", sum(p.numel() for p in weights.parameters()), "parameters", digest(dest))
    print("norm", weights.layers[0].input_layernorm.unit_offset, weights.final_norm.unit_offset)
    # Two excerpts and a silent onset from training only. No labels enter forward().
    rows = [r for r in manifest("train") if r["samples"] > 16 * 3500]
    n = 44
    data = np.stack([block_stream(pcm(r)[: (80 * n - 60) * 16], n) for r in rows[:3]])
    data[-1, :3] = 0
    outputs = []
    with torch.inference_mode():
        for x in data:
            stream = model.stream(guess=0)
            original = stream._enc_layer
            taps = {}

            def capture(
                layer, inputs, offset, back, ahead, original=original, stream=stream, taps=taps
            ):
                y = original(layer, inputs, offset, back, ahead)
                for i in (2, 5):
                    if layer is weights.layers[i]:
                        # Include stable frames in the first prefix updates.
                        h = torch.cat([stream.fin[i + 1], y], dim=1)
                        pos = [5, 2] if i == 2 else [9, 6, 3, 1]
                        taps[i] = torch.stack(
                            [h[0, -j] if h.shape[1] >= j else h.new_zeros(320) for j in pos]
                        )
                return y

            stream._enc_layer = capture
            states = []
            for block in x:
                stream._encode(stream._embed(block))
                states.append(torch.cat([taps[2], taps[5]]).numpy())
            outputs.append(np.stack(states))
    result = PILOT / "reference.npz"
    np.savez(result, x=data, y=np.stack(outputs))
    write(
        PILOT / "encoder.json",
        {
            "revision": REVISION,
            "weights": digest(dest),
            "reference": digest(result),
            "taps": [[3, 5], [3, 2], [6, 9], [6, 6], [6, 3], [6, 1]],
        },
    )
    print("ready", data.shape, np.stack(outputs).shape, round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    main()
