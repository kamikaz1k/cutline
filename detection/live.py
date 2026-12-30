"""Bounded causal MLX replay for computing time-to-alert on a single stream."""

import argparse
import time
from collections import Counter

import numpy as np
import mlx.core as mx
from mlx_audio.stt.models.nemotron_asr.audio import log_mel_spectrogram_frames
from mlx_audio.stt.models.nemotron_asr.streaming import _stream_block

from . import nemotron as engine
from .corpus import audio, dataset, ROOT, write
from .tokens import Tracker, steps, recognize
from .progress import report


class Stream:
    """Each step consumes only newly arrived PCM. All caches have a fixed bound."""

    def __init__(self, net, decoder, chunk, fast=None):
        if chunk not in (1, 4):
            raise ValueError("Expected 80 or 320 ms")
        self.net = net
        self.decoder = decoder
        self.k = chunk
        self.tail = None
        self.att = [None] * len(net.encoder.layers)
        self.conv = [None] * len(net.encoder.layers)
        self.idx = 0
        self.tracker = Tracker()
        self.state = None
        self.fast = fast
        self.context = None

    def step(self, block, *, debug=False, taps=None):
        # The subsampler uses only mel indices through 8*f to emit frame f.
        # Centered STFT support ends 16 ms later, rounded to a 20 ms block.
        size = self.k * 1280 - (960 if self.tail is None else 0)
        if block.ndim != 1 or block.size != size:
            raise ValueError("Incorrect amount of new PCM")
        first = max(0, self.idx - 2)
        raw_start = max(0, first * 1280 - 320)
        left = 0 if first == 0 else 2
        raw = block if self.tail is None else np.concatenate((self.tail, block))
        next_start = max(0, (self.idx + self.k - 2) * 1280 - 320)
        self.tail = raw[next_start - raw_start :].copy()
        length = (self.idx + self.k - 1 - first) * 8 + 1
        win = log_mel_spectrogram_frames(
            mx.array(raw, dtype=mx.float32), self.net.preprocessor_config, left, left + length
        ).astype(mx.float16)
        start = self.idx - first
        enc = self.net.encoder
        h = enc.pre_encode(win, mx.array([win.shape[1]], dtype=mx.int32))[0][
            :, start : start + self.k
        ]
        if h.shape[1] != self.k:
            raise ValueError("Incremental feature frame error")
        if self.fast is not None:
            h, intermediate, self.context = self.fast.step(h, self.context, self.idx)
            if taps is not None:
                taps.extend((intermediate, h))
        else:
            for i, layer in enumerate(enc.layers):
                h, self.att[i], self.conv[i] = _stream_block(
                    layer,
                    h,
                    enc.pos_enc,
                    self.att[i],
                    self.conv[i],
                    56,
                    enc.args.conv_kernel_size - 1,
                )
                if taps is not None and i + 1 in (16, 24):
                    taps.append(h)
        if self.decoder is None:
            ids = [[]]
        else:
            activations = self.net.apply_prompt(h, "en-US")
            ids, self.state = self.decoder(activations, [self.k], self.state)
        self.idx += self.k
        for _, token in ids[0]:
            self.tracker.push(self.decoder.vocab[token], (self.idx - 1) * 80 + 20)
        caches = self.context if self.context is not None else (self.att, self.conv)
        mx.eval(caches, h, taps if taps is not None else [])
        if debug:
            return win[:, -8 * self.k :], h, [(f + self.idx - self.k, t) for f, t in ids[0]]


def blocks(x, k):
    length = steps(len(x))
    x = np.pad(x, (0, length * 1280 + 320 - len(x)))
    prev = 0
    for step in range(k, length + 1, k):
        end = (step - 1) * 1280 + 320
        yield x[prev:end]
        prev = end


def parity(net, dec, rows, k):
    count = Counter()
    maxed = 0.0
    means = []
    for a in range(0, len(rows), 8):
        group = rows[a : a + 8]
        waves = [audio(r) for r in group]
        lengths = [steps(len(x)) for x in waves]
        t = max(lengths)
        mels = mx.concatenate([engine.mel(net, x, t) for x in waves])
        enc = engine.encode(net, mels, k)
        ids, _ = dec(net.apply_prompt(enc, "en-US"), lengths)
        for i, x in enumerate(waves):
            n = lengths[i]
            stream = Stream(net, dec, k)
            features, states, tokens = [], [], []
            for block in blocks(x, k):
                m, s, y = stream.step(block, debug=True)
                features.append(m)
                states.append(s)
                tokens += y
            spec = mx.concatenate(features, axis=1)
            hidden = mx.concatenate(states, axis=1)
            mel_diff = float(mx.max(mx.abs(spec - mels[i : i + 1, : (n - 1) * 8 + 1])))
            if mel_diff > 0.02:
                raise ValueError("Incremental frontend mismatch " + str(mel_diff))
            diff = mx.abs(hidden - enc[i : i + 1, :n])
            maxed = max(maxed, float(mx.max(diff)))
            means.append(float(mx.mean(diff.astype(mx.float32))))
            actual = stream.tracker.finish((n - 1) * 80 + 20)
            ref = recognize(ids[i], dec.vocab, n, k)
            ref = {
                name: [[category, t - 80] for category, t in alerts] for name, alerts in ref.items()
            }
            count.update(
                clips=1,
                frames=n,
                any_alert=int(bool(ref["early"])),
                alerts_identical=int(actual == ref),
                sequences_identical=int(tokens == ids[i]),
            )
    # Flip all unseen samples, including the next analysis frames. Compare the prefix.
    x = audio(rows[0])
    n = steps(len(x))
    edge = max(k, (n // 2 // k) * k)
    other = x.copy()
    first_unseen = (edge - 1) * 1280 + 320
    if first_unseen >= len(x):
        raise ValueError("No future to perturb")
    other[first_unseen:] = np.random.default_rng(249).uniform(
        -0.65, 0.65, len(other) - first_unseen
    )
    shared = engine.encode(net, mx.concatenate([engine.mel(net, x), engine.mel(net, other)]), k)
    prefix = float(mx.max(mx.abs(shared[0, :edge] - shared[1, :edge])))
    future = float(mx.max(mx.abs(shared[0, edge:] - shared[1, edge:])))
    if prefix > 0.002 or future < 0.01:
        raise ValueError(f"Future dependence check failed {prefix} {future}")
    return dict(
        count,
        encoder_max_abs=maxed,
        encoder_mean_abs=float(np.mean(means)),
        prefix_max_abs=prefix,
        perturbed_max_abs=future,
    )


def bench(net, dec, rows, k):
    # Warm with a separate development clip. The timer includes spectrogram, encoder,
    # greedy decoder, synchronizing the hardware, and accumulating live alerts.
    x = np.concatenate([audio(r) for r in rows])
    n = len(x) // 1280
    total = n // k
    warm = Stream(net, dec, k)
    for b in blocks(audio(rows[-1]), k):
        warm.step(b)
    stream = Stream(net, dec, k)
    costs = []
    late = 0.0
    end_to_end = []
    for i, b in enumerate(blocks(x, k)):
        if i == total:
            break
        start = time.perf_counter()
        stream.step(b)
        cost = 1000 * (time.perf_counter() - start)
        costs.append(cost)
        late = max(0.0, late - k * 80) + cost
        end_to_end.append(late)
        if i % 50 == 0:
            report(
                phase=5,
                chunk=k * 80,
                done=i + 1,
                total=total,
                batch=i + 1,
                batches=total,
                elapsed=sum(costs) / 1000,
                eta=0,
            )
    if len(costs) != total:
        raise ValueError("Timing sample mismatch")

    def stats(x):
        return {str(q): round(float(np.percentile(x, q)), 3) for q in (50, 90, 95, 99, 100)}

    return dict(
        pcm_ms=k * 80 * total,
        steps=total,
        compute_ms=stats(costs),
        queued_compute_ms=stats(end_to_end),
        over_step=sum(int(x > k * 80) for x in costs),
        rtf=sum(costs) / (total * k * 80),
        peak_mib=mx.get_peak_memory() / 2**20,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=32)
    p.add_argument("--seconds", type=int, default=100)
    args = p.parse_args()
    net = engine.load()
    dec = engine.Greedy(net)
    rows = dataset("dev")
    rng = np.random.default_rng(9410)
    rng.shuffle(rows)
    eligible = [r for r in rows if r["samples"] > 48000]
    selection = [r for r in eligible if r["labels"]][: args.clips // 2] + [
        r for r in eligible if not r["labels"]
    ][: args.clips - args.clips // 2]
    stream = []
    for r in rows:
        stream.append(r)
        if sum(a["samples"] for a in stream) >= args.seconds * 16000:
            break
    for k in (1, 4):
        a = parity(net, dec, selection, k)
        print("parity", k * 80, a, flush=True)
        b = bench(net, dec, stream, k)
        print("runtime", k * 80, b, flush=True)
        write(ROOT / f"live-{k * 80}.json", dict(chunk_ms=k * 80, qa=a, bench=b))
        report(
            **{
                f"nemo{k * 80}_rtf": b["rtf"],
                f"nemo{k * 80}_compute": b["compute_ms"]["95"],
                f"nemo{k * 80}_over": b["over_step"],
            },
            done=b["steps"],
            batch=b["steps"],
        )


if __name__ == "__main__":
    main()
