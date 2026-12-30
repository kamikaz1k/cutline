"""Check the portable training graph without updating weights, uploading data or starting a job."""

import argparse
import json
import sys
import time
from collections import Counter

import numpy as np
import torch

from .bird_head import TASKS, objective
from .bird_io import WEIGHTS, digest, read
from .bird_policy import LiveGate
from .bird_torch import Trainable


def events(margins, rule, phase):
    gate = LiveGate(rule)
    return [hit for j, s in enumerate(margins) if (hit := gate.push(s, phase + j * 80))]


def check(net, config, device):
    # Exercise computation and gradient flow using only generated noise.
    cfg = read(config)
    net.eval()
    with torch.no_grad():
        x = torch.randn((2, 12, 1280), device=device) * 0.1
        x[:, 0, :960] = 0
        prefix = net(x)[:, :7]
        x[:, 7:] = torch.randn_like(x[:, 7:])
        actual = net(x)[:, :7]
        torch.testing.assert_close(prefix, actual, rtol=1e-5, atol=1e-5)

    net.train()
    z = net(x)
    labels = torch.randint(6, size=z.shape[:-1], device=device)
    labels[0, -2:] = -100
    loss = objective(z, labels, z.new_tensor([1, 4, 5, 10, 14, 9]), z.new_tensor(TASKS["joint"]))
    loss.backward()
    gradients = {}
    for key, layer in (("block5", net.layers[4]), ("block6", net.layers[5]), ("head", net.head)):
        gradients[key] = (
            sum(float(p.grad.detach().square().sum()) for p in layer.parameters()) ** 0.5
        )
        assert 0 < gradients[key] < float("inf")
    groups = [id(p) for group in net.optimizer_groups() for p in group["params"]]
    assert len(groups) == len(set(groups))
    assert set(groups) == {id(p) for p in net.parameters() if p.requires_grad}
    assert all((p.grad is not None) == p.requires_grad for p in net.parameters())
    net.zero_grad(set_to_none=True)
    net.eval()

    for key, out in zip(["encoder_file", "head"], net.export_arrays(), strict=True):
        with np.load(config.parent / cfg[key], allow_pickle=False) as archive:
            assert set(archive.files) == set(out)
            for name, value in out.items():
                assert value.dtype == archive[name].dtype
                assert np.array_equal(value, archive[name]), name

    return {
        "device": str(device),
        "torch": str(torch.__version__),
        "config": digest(config),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "gradientNorms": gradients,
        "prefixMaxError": float((actual - prefix).abs().max()),
        "roundTrip": True,
    }


def profile(net, device, batches):
    """Time a disposable copy. Never retain parameters trained on synthetic data."""
    import copy

    if not 1 <= batches <= 100:
        raise ValueError("Choose between 1 and 100 synthetic batches")
    net = copy.deepcopy(net).train()
    optimizer = torch.optim.AdamW(
        net.optimizer_groups(), betas=(0.9, 0.98), eps=1e-7, weight_decay=0.01
    )
    learned = [p for p in net.parameters() if p.requires_grad]
    weights = torch.tensor([1.0, 4.0, 5.0, 10.0, 14.0, 9.0], device=device)
    importance = torch.tensor(TASKS["joint"], device=device)
    batch, steps = 4, 64
    x = torch.randn(batch, steps, 1280, device=device) * 0.1
    x[:, 0, :960] = 0
    y = torch.randint(6, (batch, steps, len(importance)), device=device)
    y[:, 0] = 0
    before = [
        layer.detach().clone()
        for layer in (net.layers[4]["proj"], net.layers[5]["proj"], net.head.out.weight)
    ]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for j in range(batches + 1):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(net(x), y, weights, importance)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learned, 2.0, error_if_nonfinite=True)
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if j:
            times.append(elapsed)
        if j and j % 10 == 0:
            print(f"Timed {j} / {batches} synthetic batches", file=sys.stderr, flush=True)
    after = [net.layers[4]["proj"], net.layers[5]["proj"], net.head.out.weight]
    assert all(
        torch.isfinite(p).all() and not torch.equal(a, p)
        for a, p in zip(before, after, strict=True)
    )
    return {
        "batches": batches,
        "batchSize": batch,
        "ticksPerClip": steps,
        "warmup": 1,
        "medianMS": float(np.median(times) * 1000),
        "p95MS": float(np.percentile(times, 95) * 1000),
        "ticksPerSecond": batches * batch * steps / sum(times),
        "peakCudaMiB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    }


@torch.no_grad()
def local_comparison(net, device, all_clips=False, notify=None):
    from .bird_data import PILOT
    from .bird_features import Features
    from .earlybird_corpus import pcm
    from .earlybird_stream import block_stream

    base = Trainable(WEIGHTS / "candidate-04.json").eval().to(device)
    with np.load(PILOT / "reference.npz", allow_pickle=False) as sample:
        y = base.features(torch.from_numpy(sample["x"]).to(device)).cpu().numpy()
        error = y - sample["y"]
        relative = float(np.linalg.norm(error.ravel()) / np.linalg.norm(sample["y"].ravel()))
        assert relative < 0.02
    del base

    dev = Features("dev", verify=False)
    root = PILOT / "run-05"
    cfg = read(WEIGHTS / "detector.json")
    original = read(root / "best.json")
    assert cfg["encoder_sha256"] == original["encoder"] and cfg["sha256"] == original["digest"]
    assert digest(root / "dev.npy") == original["dev"]
    expected = np.load(root / "dev.npy", allow_pickle=False, mmap_mode="r")
    assert expected.shape == (dev.ticks, 8, 5)
    errors, mismatched = [], Counter()
    current, saved = {}, {}
    started = time.perf_counter()
    counts = (
        Counter(r["kind"] for r in dev.rows)
        if all_clips
        else {"target": 24, "ordinary": 12, "confusable": 12}
    )
    if notify:
        notify(0, len(dev.rows), 0)
    # Evenly spaced in the immutable feature order, chosen without inspecting logits.
    for kind, n in counts.items():
        indices = [i for i, r in enumerate(dev.rows) if r["kind"] == kind]
        assert n <= len(indices)
        for j in np.linspace(0, len(indices) - 1, n, dtype=int):
            i = indices[j]
            _, steps, phase = dev.meta[i]
            start = dev.offsets[i]
            raw = block_stream(pcm(dev.rows[i]), steps, phase)
            out = net(torch.from_numpy(raw[None]).to(device))[0]
            scores = (out[..., 1:] - out[..., :1]).cpu().numpy()
            gold = expected[start : start + steps]
            errors.append(abs(scores - gold))
            mine = events(scores, cfg["rule"], phase)
            theirs = events(gold, cfg["rule"], phase)
            current[i] = mine
            saved[i] = theirs
            mismatched[kind] += int(mine != theirs)
            if notify and len(current) % 100 == 0 and len(current) < len(dev.rows):
                notify(len(current), len(dev.rows), sum(mismatched.values()))
            if len(current) % 250 == 0:
                print(
                    "Clips",
                    len(current),
                    "/",
                    sum(counts.values()),
                    "elapsed",
                    round(time.perf_counter() - started, 1),
                    "s",
                    flush=True,
                )
    delta = np.concatenate(errors)
    del errors
    assert np.isfinite(delta).all()
    result = {
        "stockRelativeError": relative,
        "devClips": counts,
        "devTicks": len(delta),
        "devMeanAbsError": float(delta.mean()),
        "devMaxAbsError": float(delta.max()),
        "devP99AbsError": float(np.quantile(delta, 0.99)),
        "differentAlertSequences": sum(mismatched.values()),
        "changedByType": dict(mismatched),
        "alertsTorch": sum(map(len, current.values())),
        "alertsMLX": sum(map(len, saved.values())),
    }
    if all_clips:
        from .bird_policy import Development

        assert len(current) == len(dev.rows) and len(delta) == dev.ticks
        scoring = Development(dev)
        result["torchDev"] = scoring.grade(current)
        result["mlxDev"] = scoring.grade(saved)
        reference_metrics = read(root / "selected.json")["20"]["metrics"]
        assert result["mlxDev"] == reference_metrics
        if notify:
            notify(len(current), len(dev.rows), sum(mismatched.values()))
    return result


def progress(done, n, changes):
    from matchbox.podcast_report import publish

    publish(
        {
            "evaluation": {
                "pilot_port_count": done,
                "pilot_port_total": n,
                "pilot_port_diff": changes,
                "pilot_port_stamp": time.time(),
            }
        },
        merge="evaluation",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Publish local CPU audit counts to the private dashboard",
    )
    parser.add_argument(
        "--all-dev", action="store_true", help="Compare every development clip on this machine"
    )
    parser.add_argument(
        "--compare-local",
        action="store_true",
        help="Read local references and save aggregate diagnostics",
    )
    args = parser.parse_args()
    if args.progress and (not args.all_dev or args.device != "cpu"):
        parser.error("Local dashboard updates require --all-dev --device cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(43067)
    config = WEIGHTS / "detector.json"
    net = Trainable(config).to(args.device)
    result = check(net, config, args.device)
    if args.compare_local or args.all_dev:
        from .bird_data import PILOT
        from .earlybird_corpus import write

        result.update(
            local_comparison(net, args.device, args.all_dev, progress if args.progress else None)
        )
        scope = "-dev" if args.all_dev else ""
        write(PILOT / f"torch-check-{args.device}{scope}.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
