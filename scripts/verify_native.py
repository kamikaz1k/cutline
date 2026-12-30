"""End-to-end Core ML regression and compute-plan report on Apple Silicon."""

import argparse
import json
import selectors
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path("artifacts/matchbox")
ASSETS = Path("apple/Assets")


def run(input_f32, prefix, device, delay, assets=ASSETS):
    subprocess.run([BASE / "censor-bench", assets, input_f32, prefix, device, str(delay)], check=True)
    return json.loads(prefix.with_suffix(".json").read_text())


def expected(audio, report, mute):
    out = audio.copy()
    for region in report["masks"]:
        start = 16 * region["startMS"]
        end = min(16 * region["endMS"], len(out))
        t = np.arange(start, end)
        fade = np.minimum(1, np.minimum(t - start, end - 1 - t) / 80)
        out[start:end] = 0 if mute else 0.14 * fade * np.sin(2 * np.pi * (t % 16) / 16)
    return out


def live(pcm, delay, mode, assets=ASSETS):
    command = [BASE / "censor-stream", assets, mode, str(delay)]
    if mode != "mute" or delay != 500:
        return subprocess.run(command, input=pcm, stdout=subprocess.PIPE, check=True).stdout
    # A pipe that buffers the entire file would deadlock here. Feed exactly
    # enough for one output block and require its return *before* EOF.
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            n = (delay // 20 + 1) * 1280
            with selectors.DefaultSelector() as selector:
                selector.register(p.stdout, selectors.EVENT_READ)
                p.stdin.write(pcm[:n])
                p.stdin.flush()
                if not selector.select(timeout=20):
                    raise TimeoutError("No output before end of stream")
                first = p.stdout.read(1280)
            assert len(first) == 1280
            rest, _ = p.communicate(pcm[n:], timeout=90)
            assert p.returncode == 0
            return first + rest
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


def stereo_check(audio, assets=ASSETS):
    from scipy.signal import resample_poly

    # Test a second sample rate and asymmetric source channels. Only the
    # analysis copy is resampled. Every other decoded sample must be unchanged.
    with tempfile.TemporaryDirectory() as root:
        src = Path(root) / "stereo.wav"
        dest = Path(root) / "muted.wav"
        x = resample_poly(audio, 3, 1)
        sf.write(src, np.column_stack((x, 0.65 * x)), 48000, subtype="PCM_16")
        result = subprocess.run(
            [BASE / "censor-render", assets, src, dest, "mute", "500"],
            stdout=subprocess.PIPE,
            check=True,
        )
        report = json.loads(result.stdout)
        original, sr = sf.read(src, dtype="float32")
        out, rate = sf.read(dest, dtype="float32")
        assert original.shape == out.shape and sr == rate == 48000 and report["masks"]
        masked = np.zeros(len(out), bool)
        for span in report["masks"]:
            masked[48 * span["startMS"] : 48 * span["endMS"]] = True
        np.testing.assert_array_equal(out[~masked], original[~masked])
        assert np.count_nonzero(out[masked]) == 0
        return dict(
            frames=len(out),
            sample_rate=rate,
            channels=2,
            muted=int(masked.sum()),
            unmodified=int((~masked).sum()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/matchbox/detector.pt"))
    parser.add_argument("--out", type=Path, default=BASE / "native")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(args.assets / "Example.wav", dtype="float32")
    assert sr == 16000 and x.ndim == 1 and len(x) % 320
    file = folder / "demo.f32"
    x.tofile(file)
    summary = {}
    for delay in (500, 250, 150, 750):
        prefix = folder / ("ane" if delay == 500 else f"ane-{delay}")
        report = run(file, prefix, "ane", delay, args.assets)
        for mode in ("mute", "beep") if delay == 500 else ("mute",):
            actual = np.frombuffer(live(x.tobytes(), delay, mode, args.assets), dtype=np.float32)
            np.testing.assert_allclose(actual, expected(x, report, mode == "mute"), rtol=0, atol=1e-6)
            print(mode, delay, "all", len(actual), "samples match", flush=True)
        summary[str(delay)] = dict(masks=report["masks"], events=len(report["events"]))
    run(file, folder / "cpu", "cpu", 500, args.assets)
    summary["stereo"] = stereo_check(x, args.assets)
    print("stereo", summary["stereo"], flush=True)
    if not args.skip_reference:
        import torch
        from matchbox.model import restore
        from matchbox.data import example
        from matchbox.evaluate import dense_probs, detect, metrics
        from matchbox.stream import Policy

        torch.set_num_threads(1)
        model, front, right = restore(args.checkpoint, 6)
        with torch.inference_mode():
            reference = dense_probs(example({"events": []}, front, right, x)[0], model)
        for device in ("ane", "cpu"):
            actual = np.fromfile(folder / (device + ".scores"), dtype=np.float32).reshape(-1, 6)
            assert actual.shape == reference.shape and np.isfinite(actual).all()
            delta = np.abs(actual - reference)
            agreement = int((reference.argmax(-1) == actual.argmax(-1)).sum())
            assert agreement / len(reference) > 0.99 and float(delta.mean()) < 0.001
            summary[device] = dict(
                agreement=agreement,
                frames=len(actual),
                max_abs=float(delta.max()),
                mean_abs=float(delta.mean()),
            )
            print(device, summary[device])
        events = [
            event
            for clip in json.loads((args.assets / "Example.json").read_text())
            for event in clip["events"]
        ]
        settings = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        preset = Policy(**settings.get("policies", {}).get("preview", {}))
        summary["reference"] = metrics(
            [(dict(events=events, seconds=len(x) / sr), detect(reference, right, preset))], preset
        )
    (folder / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
