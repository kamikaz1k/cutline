"""MLX Nemotron 3.5 streaming ASR. Batched, chunk-masked evaluation and cached single-stream QA."""

import time

import mlx.core as mx
import numpy as np
from mlx_audio.stt import load_model
from mlx_audio.stt.models.nemotron_asr import tokenizer as tok
from mlx_audio.stt.models.nemotron_asr.audio import log_mel_spectrogram
from mlx_audio.stt.models.nemotron_asr.conformer import create_chunked_limited_mask
from mlx_audio.stt.models.nemotron_asr.streaming import stream_encode

from .corpus import MODEL
from .tokens import steps, recognize


def load():
    mx.set_cache_limit(512 * 1024**2)
    net = load_model(str(MODEL.resolve()))
    net.set_dtype(mx.float16)
    net.eval()
    mx.eval(net.parameters())
    if net.preprocessor_config.normalize != "NA" or net.encoder.args.xscaling:
        raise ValueError("This comparison requires causal unnormalized features")
    return net


def pieces(net):
    return [tok.decode([i], net.vocabulary) for i in range(net.blank_id)]


def mel(net, x, frames=None):
    length = frames or steps(len(x))
    target = length * 1280 + 320
    if target < len(x):
        raise ValueError("Truncated source")
    audio = mx.array(np.pad(x, (0, target - len(x))), dtype=mx.float32)
    return log_mel_spectrogram(audio, net.preprocessor_config)[:, : length * 8].astype(mx.float16)


def encode(net, inputs, chunk, features=None):
    if chunk not in (1, 4) or inputs.shape[1] % (chunk * 8):
        raise ValueError("Untrained or incomplete chunk")
    # Pre-encode is causal. A padding-only frame after the last full chunk belongs
    # to the next masked chunk, and is discarded.
    block = net.encoder
    b, t, _ = inputs.shape
    enc, _ = block.pre_encode(inputs, mx.full((b,), t, dtype=mx.int32))
    enc, pos = block.pos_enc(enc[:, : t // 8])
    # MLX Audio 0.4.5 stores one shared position table; its attention reshape
    # expects one table per stream. Broadcasting changes no position values.
    pos = mx.broadcast_to(pos, (b, *pos.shape[1:]))
    mask = create_chunked_limited_mask(enc.shape[1], 56, chunk - 1).astype(enc.dtype)
    for i, layer in enumerate(block.layers, 1):
        enc = layer(enc, pos, mask)
        if features is not None and i in (16, 24):
            features.append(enc)
    return enc


class Greedy:
    """Greedy RNN-T with one independent predictor state per stream."""

    def __init__(self, model):
        self.net = model
        self.blank = model.blank_id
        self.step = mx.compile(self._step)
        self.vocab = pieces(model)

    def start(self, b):
        pred, (h, c) = self.net.decoder(None, None)
        return (
            mx.repeat(pred.astype(mx.float16), b, axis=0),
            mx.repeat(h.astype(mx.float16), b, axis=1),
            mx.repeat(c.astype(mx.float16), b, axis=1),
        )

    def _step(self, data, lengths, index, count, pred, h, c):
        # Cache the predictor output on blanks. The library's predictor is single
        # stream, so run the LSTM with batch as the leading axis and one time step.
        rows = mx.arange(data.shape[0])
        x = data[rows, mx.minimum(index, data.shape[1] - 1)][:, None]
        out = self.net.joint(x, pred)
        y = mx.argmax(out.reshape((len(rows), -1)), axis=1).astype(mx.int32)
        y = mx.where(index < lengths, y, self.blank)
        nonblank = y != self.blank
        embed = self.net.decoder.prediction
        state = embed["embed"](y[:, None])
        hs, cs = [], []
        for j, layer in enumerate(embed["dec_rnn"].lstm):
            state, cell = layer(state, hidden=h[j], cell=c[j])
            hs.append(state[:, 0])
            cs.append(cell[:, 0])
        p = mx.where(nonblank[:, None, None], state, pred)
        h = mx.where(nonblank[None, :, None], mx.stack(hs), h)
        c = mx.where(nonblank[None, :, None], mx.stack(cs), c)
        advance = (~nonblank) | ((count + 1) >= self.net.max_symbols)
        return index + advance.astype(mx.int32), mx.where(advance, 0, count + 1), p, h, c, y

    def __call__(self, data, lengths, state=None):
        b, n, _ = data.shape
        p, h, c = self.start(b) if state is None else state
        index = mx.zeros((b,), mx.int32)
        count = mx.zeros_like(index)
        limits = mx.array(lengths, dtype=mx.int32)
        emitted = [[] for _ in lengths]
        done = 0
        while True:
            events = []
            for _ in range(1 if n < 8 else 8):
                prev = index
                index, count, p, h, c, y = self.step(data, limits, index, count, p, h, c)
                events.append(mx.stack([prev, y], axis=1))
                done += 1
            trace = mx.stack(events)
            mx.eval(trace, p, h, c, index)
            trace = np.asarray(trace)
            for t, i in zip(*np.nonzero(trace[:, :, 1] != self.blank)):
                emitted[i].append((int(trace[t, i, 0]), int(trace[t, i, 1])))
            if (np.asarray(index) >= lengths).all():
                break
            if done > self.net.max_symbols * n:
                raise RuntimeError("Unbounded RNN-T output")
        return emitted, (p, h, c)

    def batch(self, waves, chunk):
        lengths = [steps(len(x)) for x in waves]
        mels = mx.concatenate([mel(self.net, x, max(lengths)) for x in waves])
        prompts = self.net.apply_prompt(encode(self.net, mels, chunk), "en-US")
        ids, _ = self(prompts, lengths)
        return [
            recognize(tokens, self.vocab, n, chunk) for tokens, n in zip(ids, lengths, strict=True)
        ]


def probe():
    from .corpus import audio, dataset
    from mlx.utils import tree_flatten

    start = time.monotonic()
    net = load()
    print(
        "Loaded",
        sum(int(t.size) for _, t in tree_flatten(net.parameters())),
        time.monotonic() - start,
        flush=True,
    )
    batch = Greedy(net)
    rows = [r for r in dataset("dev") if r["labels"] and 40000 <= r["samples"] <= 80000][:12]
    waves = [audio(r) for r in rows]
    lengths = [steps(len(x)) for x in waves]
    print("lengths", lengths)
    for chunk in [4, 1]:
        start = time.monotonic()
        mels = mx.concatenate([mel(net, x, max(lengths)) for x in waves])
        data = net.apply_prompt(encode(net, mels, chunk), "en-US")
        mx.eval(data)
        print("encoded", data.shape, data.dtype, time.monotonic() - start)
        ids, _ = batch(data, lengths)
        print("decode elapsed", time.monotonic() - start, "tokens", list(map(len, ids)))
        for j in range(2):
            n = lengths[j]
            clip = mels[j : j + 1, : n * 8]

            def cached():
                # Include another full silent chunk after the last one so this check
                # does not exercise NeMo's extra terminal convolution padding frame.
                inputs = mx.pad(clip, ((0, 0), (0, chunk * 8), (0, 0)))
                for i, out in enumerate(
                    stream_encode(net, inputs, "en-US", att_context_size=[56, chunk - 1])
                ):
                    if i * chunk >= n:
                        break
                    yield out

            native = mx.concatenate(list(cached()), axis=1)
            mx.eval(native)
            diff = mx.abs(native - data[j : j + 1, :n])
            actual = list(net._decode_prompted_chunks(iter([native])))[-1]
            lib = [(round(t.start / 0.08), t.id) for s in actual.sentences for t in s.tokens]
            own = [(f, i) for f, i in ids[j] if batch.vocab[i]]
            print(
                "cached",
                j,
                "max",
                float(mx.max(diff)),
                "mean",
                float(mx.mean(diff)),
                "token_agreement",
                own == lib,
                "targets",
                rows[j]["labels"],
                recognize(ids[j], batch.vocab, n, chunk),
            )
        for i in range(2):
            start = time.monotonic()
            results = batch.batch(waves, chunk)
            print(
                "batch timing",
                round(time.monotonic() - start, 3),
                "matches",
                sum(int(bool(v["early"])) for v in results),
                "peak_GB",
                round(mx.get_peak_memory() / 1e9, 2),
                flush=True,
            )


if __name__ == "__main__":
    probe()
