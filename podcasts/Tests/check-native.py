"""Compare native Metal inference to MLX. Timing accuracy is tested separately."""
import argparse
import json
from pathlib import Path
import time
import wave

import numpy as np

from detection.compress import load_reduced
from detection.direct import Incremental, load_head, quantize
from detection.fast import CachedEncoder
from detection.live import Stream
from detection.nemotron import Greedy
from detection.staged import Backstop, StagedGate, load_rule

OUT = Path("artifacts/podcasts/paired")


def reference(file, count, pace):
    with wave.open(str(file), "rb") as f:
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    net = load_reduced(4)
    decoder = Greedy(net)
    model = Stream(net, decoder, 1, CachedEncoder(net))
    head = Incremental(load_head()[0])
    rule = load_rule()
    gate, merge = StagedGate(rule), Backstop(rule)
    rows = []
    start = 0
    for i in range(count):
        began = time.monotonic()
        end = 320+i*1280
        assert end <= len(x)
        taps = []
        _, _, tokens = model.step(x[start:end], taps=taps, debug=True)
        start = end
        features = np.stack([np.asarray(v)[0, 0] for v in taps])
        scores = head.step(quantize(features))
        acoustic = gate.push(scores)
        ids = [int(l) for l, _ in merge.step([acoustic] if acoustic else [], model.tracker.early)]
        model.tracker.early.clear()
        model.tracker.closed.clear()
        row = dict(alerts=ids, tokens=[int(t) for _,t in tokens], margins=scores[:2].flatten().tolist())
        if i < 4 or i % 20 == 0:
            row["taps"] = features.astype(np.float32).tolist()
        rows.append(row)
        if pace > 0:
            time.sleep(max(0, pace/1000 - (time.monotonic()-began)))
    (OUT / "mlx.json").write_text(json.dumps(rows, allow_nan=False))


def compare(count):
    native = json.loads((OUT / "native.json").read_text())
    mlx = json.loads((OUT / "mlx.json").read_text())
    assert len(native) == count and len(mlx) >= count
    def alerts(rows):
        return [(20+80*i,x) for i,r in enumerate(rows[:count]) for x in r["alerts"]]
    print("MLX", alerts(mlx)[:18])
    print("Metal", alerts(native)[:18])
    diffs = [i for i,(a,b) in enumerate(zip(native,mlx)) if a["tokens"] != b["tokens"]]
    print("different token frames",len(diffs),"of",count,diffs[:7])
    err = np.abs([np.subtract(a["margins"], b["margins"]) for a,b in zip(native,mlx)])
    print("score absolute error (median / p95 / max)", np.percentile(err,[50,95,100]))
    sims = []
    for i,(a,b) in enumerate(zip(native,mlx)):
        if "taps" in a:
            left,right = np.array(a["taps"]),np.array(b["taps"])
            cos = np.sum(left*right,axis=-1)/(np.linalg.norm(left,axis=-1)*np.linalg.norm(right,axis=-1))
            if i < 4:
                print(i, "tap cosine", cos)
            sims.append(cos)
    print("minimum tap cosine",np.min(sims,axis=0))
    if alerts(native) != alerts(mlx) or np.min(sims) < .97:
        raise ValueError("Check native implementation against MLX")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav",type=Path)
    parser.add_argument("frames",type=int)
    parser.add_argument("--pace",type=int,default=80)
    parser.add_argument("--reuse",action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        reference(args.wav,args.frames,args.pace)
    compare(args.frames)
