"""Export the streaming encoder and its immutable DSP constants, offline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import SPAN, restore
from .stream import STEP, first_seen_ms
from .vocabulary import CLASSES


def export(checkpoint, output, views=1):
    import coremltools as ct

    torch.set_num_threads(1)
    model, front, right = restore(checkpoint, views)
    output.mkdir(parents=True, exist_ok=True)
    from .spatial import Valid

    # At the two operating points, rounding probabilities to FP16 can
    # change the gate decision. Swift normalizes six logits in Float32.
    module = Valid(model).eval()
    x = torch.zeros(1, 64, views, SPAN + STEP - 1)
    traced = torch.jit.trace(module, x)
    package = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
        inputs=[ct.TensorType(name="mfcc", shape=x.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="scores", dtype=np.float32)],
    )
    package.short_description = "MatchboxNet speech redaction pilot, 20 ms steps"
    package.user_defined_metadata["right"] = str(right)
    package.user_defined_metadata["output_type"] = "logits"
    package.user_defined_metadata["agc"] = "1" if front.agc else "0"
    package.user_defined_metadata["normalize"] = "1" if front.normalize else "0"
    package.user_defined_metadata["views"] = str(views)
    package.user_defined_metadata["class_ids"] = json.dumps(list(range(len(CLASSES))))
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, settings in checkpoint_data.get("policies", {}).items():
        package.user_defined_metadata[key] = json.dumps(settings)
    if checkpoint_data.get("research_interviews"):
        package.user_defined_metadata["experimental_data"] = "CORAAL, local noncommercial research"
    if checkpoint_data.get("podcast_supervision"):
        package.user_defined_metadata["podcast_training"] = (
            "NaturalVoices speech, local research. See project attribution."
        )
        package.user_defined_metadata["checkpoint_sha256"] = checkpoint_data.get(
            "source_digest", "unpackaged"
        )
    package.save(str(output / "Redactor.mlpackage"))
    with (output / "MFCC.bin").open("wb") as f:
        for tensor in (front.window, front.mel, front.dct):
            f.write(tensor.numpy().astype("<f4").tobytes())
    print("Saved", output, "right", right, "first block ms", first_seen_ms(right))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--views", type=int, choices=(1, 6), default=1)
    a = p.parse_args()
    export(a.checkpoint, a.output, a.views)
