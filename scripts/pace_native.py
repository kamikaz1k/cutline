"""Measure a paced native Core ML pipe without playing any audio.

At steady state every 20 ms input must produce exactly one 20 ms output.
Measure process startup separately. This is a Mac scheduling diagnostic, not
an iPhone audio-session, thermal or route-latency measurement.
"""

import argparse
import json
import selectors
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path("artifacts/matchbox")
BLOCK_BYTES = 4 * 320
DELAY_BLOCKS = 25


def send_receive(pipe, selector, block):
    pipe.stdin.write(block)
    pipe.stdin.flush()
    if not selector.select(timeout=15):
        raise TimeoutError("No response to live PCM")
    received = pipe.stdout.read(BLOCK_BYTES)
    if len(received) != BLOCK_BYTES:
        raise RuntimeError("Dropped or incomplete output block")
    return received


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--out", type=Path, default=BASE / "native/paced.json")
    p.add_argument("--assets", type=Path, default=Path("apple/Assets"))
    args = p.parse_args()
    if args.seconds < 1:
        p.error("Choose a positive duration")
    x, sr = sf.read(args.assets / "Example.wav", dtype="float32")
    assert sr == 16000 and x.ndim == 1
    n = args.seconds * 50
    feed = np.resize(x, n * 320).reshape(n, 320)
    silence = bytes(BLOCK_BYTES)
    costs, scheduled = [], []
    startup = time.perf_counter()
    with subprocess.Popen(
        [BASE / "censor-stream", args.assets, "mute", "500"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as pipe:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(pipe.stdout, selectors.EVENT_READ)
                pipe.stdin.write(silence * DELAY_BLOCKS)
                assert send_receive(pipe, selector, silence) == silence
                start = time.perf_counter()
                changed = 0
                for i, block in enumerate(feed):
                    target = start + i * 0.02
                    if target > time.perf_counter():
                        time.sleep(max(0, target - time.perf_counter()))
                    sent = time.perf_counter()
                    output = send_receive(pipe, selector, block.tobytes())
                    tick = time.perf_counter()
                    expected = feed[i - DELAY_BLOCKS].tobytes() if i >= DELAY_BLOCKS else silence
                    changed += int(output != expected)
                    costs.append((tick - sent) * 1000)
                    scheduled.append((tick - target) * 1000)
                elapsed = tick - start
            tail, _ = pipe.communicate(timeout=20)
            assert pipe.returncode == 0 and len(tail) == BLOCK_BYTES * DELAY_BLOCKS
        finally:
            if pipe.poll() is None:
                pipe.kill()
                pipe.wait()
    assert changed > 0, "Detector did not change any of the streamed samples"
    stats = dict(
        input_seconds=args.seconds,
        elapsed_s=elapsed,
        delay_ms=500,
        blocks=n,
        changed_blocks=changed,
        startup_and_prime_ms=(start - startup) * 1000,
        round_trip_ms={str(q): round(float(np.percentile(costs, q)), 3) for q in (50, 95, 99, 100)},
        over_reserve=sum(t > 10 for t in costs),
        over_period=sum(t > 20 for t in costs),
        scheduled_over_period=sum(t > 20 for t in scheduled),
        tail_samples=len(tail) // 4,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
