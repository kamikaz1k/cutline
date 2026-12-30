"""Development-only rule search. Save portable candidate weights and an explicit lock."""

import argparse
import time

import numpy as np

from .bird_data import PILOT, WEIGHTS, progress, read
from .bird_features import Features
from .bird_policy import Development
from .earlybird_corpus import digest, write


def experiment(run):
    folder = PILOT / f"run-{run:02d}"
    meta = read(folder / "best.json")
    extension = "npz" if "encoder" in meta else "pt"
    assert meta["digest"] == digest(WEIGHTS / f"run-{run:02d}.{extension}")
    if "encoder" in meta:
        assert meta["encoder"] == digest(WEIGHTS / f"speech-{run:02d}.npz")
    assert meta["dev"] == digest(folder / "dev.npy")
    return folder, meta


def search(data, dev, run):
    folder, meta = experiment(run)
    kind = read(folder / "settings.json")["config"]["kind"]
    scores = np.load(folder / "dev.npy", allow_pickle=False)
    assert scores.shape == (data.ticks, 8, 5)
    if (folder / "search.json").is_file():
        old = read(folder / "search.json")
        assert meta == old["source"]
        records = old["grid"]
    else:
        records = dev.select(scores, kind, True, (20, 48))
        write(folder / "search.json", {"source": meta, "grid": records})
    allbest = {}
    for limit in (20, 48):
        best = max((r for r in records if r["limit"] == limit), key=lambda r: r["score"])
        events = dev.events(scores, best["rule"])
        assert best["metrics"] == dev.grade(events)
        allbest[str(limit)] = dict(
            **best, cost20=dev.grade(events, 20), forward400=dev.grade(events, 8, 400)
        )
        print("Run", run, kind, "limit", limit, "selected", best, flush=True)
    write(folder / "selected.json", allbest)
    return allbest


def export(run):
    import torch

    from .bird_fit import load
    from .bird_head import inference

    torch.set_num_threads(1)
    folder, meta = experiment(run)
    result = read(folder / "selected.json")["20"]
    if "encoder" in meta:
        dest = WEIGHTS / f"candidate-{run:02d}.json"
        cfg = read(dest)
        assert cfg["encoder_sha256"] == meta["encoder"] and cfg["sha256"] == meta["digest"]
        cfg["rule"] = result["rule"]
        net, _ = load(WEIGHTS / f"run-{cfg['base']:02d}.pt")
        with np.load(WEIGHTS / cfg["head"], allow_pickle=False) as trained:
            net.load_state_dict({k: torch.from_numpy(trained[k]) for k in trained})
        truth = inference(net, Features("train", partial=2), "cpu")
        np.save(folder / "train-check.npy", truth, allow_pickle=False)
        write(dest, cfg)
        return
    path = WEIGHTS / f"run-{run:02d}.pt"
    net, source = load(path)
    assert source["best"] == meta["best"]
    # Verify against a standalone CPU pass on two training shards. Evaluation is never fitted here.
    smoke = Features("train", partial=2)
    truth = inference(net, smoke, "cpu")
    np.save(folder / "train-check.npy", truth, allow_pickle=False)
    params = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    head = WEIGHTS / f"run-{run:02d}.npz"
    np.savez(head, **params)
    config = {
        "run": run,
        "head": head.name,
        "sha256": digest(head),
        "rule": result["rule"],
        "hop": 80,
        "train": source["train"],
        "epoch": source["best"]["epoch"],
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    write(WEIGHTS / f"candidate-{run:02d}.json", config)
    print("Ready", head, config["sha256"], flush=True)


def summary(run):
    """Report the recalibrated decision rule under the same ordinary-speech budget."""
    folder = PILOT / f"run-{run:02d}"
    epoch = read(folder / "best.json")["best"]["epoch"]
    item = read(folder / "selected.json")["20"]
    m = item["metrics"]
    prefix = f"r{run}_"
    values = {
        prefix + k: m[k] for k in ["100", "250", "500", "fp", "matched", "confusable", "missedMS"]
    }
    variant = ["joint", "later", "early", "distill", "tuned", "short"].index(item["rule"]["kind"])
    if read(folder / "settings.json")["config"].get("shift"):
        variant = 6
    values.update({prefix + "epoch": epoch, prefix + "variant": variant, prefix + "calibrated": 1})
    return values


def seal(run):
    cfg = WEIGHTS / f"candidate-{run:02d}.json"
    config = read(cfg)
    assert config["sha256"] == digest(WEIGHTS / config["head"])
    if "encoder_file" in config:
        assert config["encoder_sha256"] == digest(WEIGHTS / config["encoder_file"])
    folder = PILOT / f"run-{run:02d}"
    if (folder / "endings.json").exists():
        edits = read(folder / "endings.json")
        assert (
            edits["base"]["counts"]["250"]["accepted"]
            == read(folder / "selected.json")["20"]["metrics"]["250"]
        )
        config["extension"] = edits["selected"]["rule"]
        if (folder / "profiles.json").exists():
            config["profiles"] = {
                k: {field: v[field] for field in ("delay", "limit", "rule", "extension")}
                for k, v in read(folder / "profiles.json").items()
            }
    if (folder / "speed.json").exists():
        audit = read(folder / "speed.json")
        assert audit["config"] == digest(cfg)
        common = next(point for point in audit["measurements"] if point["hop"] == 80)
        config["reuse_mask"] = common["faster"] and common["max_delta"] == 0
    dest = WEIGHTS / "detector.json"
    if dest.exists() and read(dest) != config:
        raise ValueError("A detector has already been locked")
    write(dest, config)
    print("Locked", run, digest(dest), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=int, nargs="+")
    p.add_argument("--lock", type=int)
    args = p.parse_args()
    start = time.monotonic()
    progress(7, 0, len(args.runs), start)
    features = Features("dev", verify=False)
    dev = Development(features)
    for i, run in enumerate(args.runs, 1):
        search(features, dev, run)
        export(run)
        progress(7, i, len(args.runs), start, **summary(run))
    if args.lock:
        assert args.lock in args.runs
        seal(args.lock)


if __name__ == "__main__":
    main()
