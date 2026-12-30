"""Compare the returned PyTorch heads with both MLX paths on a training-only fixture."""

import argparse
from pathlib import Path

import numpy as np

from detection.student.shared import ROOT, digest, read, write

OUT = ROOT / "head-checks"


def heads(early):
    if early:
        meta = read(ROOT / "early.json")
        folder = ROOT / meta["folder"]
        checkpoint = folder / "early.json"
        assert digest(checkpoint) == meta["receipt"]
    else:
        from detection.student.predict import run_path

        folder = run_path()
        checkpoint = folder / "worker.json"
    result = []
    for filename, expected in sorted(read(checkpoint)["weights"].items()):
        if filename.endswith("-head.npz"):
            assert (
                Path(filename).name == filename
                and digest(folder / filename) == expected
            )
            result.append(folder / filename)
    assert 0 < len(result) <= 10 if early else len(result) == 10
    return result


def reference(path, x):
    import torch

    from detection.student.model import Head

    with torch.inference_mode(), np.load(path, allow_pickle=False) as values:
        head = Head().eval()
        head.load_state_dict({key: torch.from_numpy(values[key]) for key in values})
        output, _ = head(torch.from_numpy(x[None]))
        return (output[0, :, :, 1:] - output[0, :, :, :1]).numpy()


def verify(path, x, expected):
    import mlx.core as mx

    from detection.bird_live import head_step, load_head
    from detection.student.predict import logits

    head = load_head(path)
    data = mx.array(x)
    batch = logits(head, data[None])[0]
    state = [mx.zeros((2 << i, 256)) for i in range(5)]
    results = []
    for j in range(len(x)):
        y, state = head_step(head, data[j], state, 5)
        results.append(y)
        if j % 16 == 15:
            mx.eval(y, state)
    actual = {"batch": np.asarray(batch), "serial": np.asarray(mx.stack(results))}
    stats = {}
    for name, value in actual.items():
        np.testing.assert_allclose(value, expected, atol=2e-4, rtol=2e-5)
        stats[name] = float(np.max(np.abs(value - expected)))
    return stats


def main(mode, early):
    source = ROOT / "train-front/reference.npz"
    assert digest(source) == read(ROOT / "training.json")["reference"]["sha256"]
    with np.load(source, allow_pickle=False) as fixture:
        x = fixture["reference"].reshape(96, 1920)
    results = {}
    OUT.mkdir(exist_ok=True)
    for path in heads(early):
        ref = OUT / (path.stem + ".npy")
        receipt = ref.with_suffix(".json")
        key = {
            "weights": digest(path),
            "features": digest(source),
            "code": digest(Path(__file__)),
        }
        if mode == "torch":
            values = reference(path, x)
            assert values.shape == (96, 15, 5) and np.isfinite(values).all()
            np.save(ref, values, allow_pickle=False)
            write(receipt, {**key, "expected": digest(ref)})
        else:
            assert read(receipt) == {**key, "expected": digest(ref)}
            results[path.stem] = verify(path, x, np.load(ref, allow_pickle=False))
            print(path.stem, results[path.stem])
    if mode == "mlx":
        write(OUT / ("early-check.json" if early else "checks.json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["torch", "mlx"])
    parser.add_argument("--early", action="store_true")
    main(**vars(parser.parse_args()))
