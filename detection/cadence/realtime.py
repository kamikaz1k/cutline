"""Mutable streaming state. Every call consumes exactly 320 new 16 kHz samples."""

from copy import copy
from types import SimpleNamespace

import numpy as np

from .online import LiveHead
from .policy import Gate, predict


def batch_events(z, rule):
    assert rule["hop"] == 20
    d = SimpleNamespace(hop=20, off=np.array([0]), owners=np.zeros(len(z), np.int32), m=z)
    return predict(d, rule).get(0, [])


class DSP:
    def __init__(self, net):
        import mlx.core as mx

        from ..fast import CachedEncoder

        self.net = net
        self.full = CachedEncoder(net, intermediate_layers=(8, 12, 16, 20))
        self.partial = copy(self.full)
        self.partial.layers = self.full.layers[:8]
        self.partial.pos = self.full.pos[:8]
        self.partial.intermediate_layers = (8,)
        self.partial.call = mx.compile(self.partial._call)
        self.project = mx.compile(self._project)

    def _project(self, mel):
        import mlx.core as mx

        pre = self.net.encoder.pre_encode
        x = mel[..., None]
        for i, layer in enumerate(pre.conv):
            if i in (0, 2, 5):
                x = mx.pad(x, ((0, 0), (2, 1), (2, 1), (0, 0)))
            x = layer(x)
        index = (mel.shape[1] - 1) // 8
        h = pre.out(x[:, index : index + 1].transpose(0, 1, 3, 2).reshape(1, 1, -1))
        h = h.reshape(32, 32).astype(mx.float32)
        s = (
            (mx.maximum(mx.max(mx.abs(h), axis=-1, keepdims=True), 0.001) / 127)
            .astype(mx.float16)
            .astype(mx.float32)
        )
        q = mx.clip(mx.round(h / s), -127, 127)
        return (q * s).astype(mx.float16).reshape(1, 1, 1024)


class Features:
    def __init__(self, dsp):
        self.dsp = dsp
        self.j = 0
        self.tail = None
        self.mel = None
        self.states = [None] * 4

    def push(self, block, debug=False):
        import mlx.core as mx
        from mlx_audio.stt.models.nemotron_asr.audio import log_mel_spectrogram_frames

        if block.shape != (320,) or block.dtype != np.float32:
            raise ValueError("Expected 20 ms of mono float32 audio at 16 kHz")
        j = self.j
        phase = j % 4
        raw = block if self.tail is None else np.concatenate((self.tail, block))
        self.tail = raw[-640:].copy()
        lo, hi = (0, 1) if j == 0 else (1, 3) if j == 1 else (3, 5)
        new = log_mel_spectrogram_frames(
            mx.array(raw), self.dsp.net.preprocessor_config, lo, hi
        ).astype(mx.float16)
        self.mel = new if self.mel is None else mx.concatenate((self.mel, new), axis=1)[:, -17:]
        n = 1 + 8 * min(2, j // 4)
        x = self.dsp.project(self.mel[:, -n:])
        path = self.dsp.partial if phase else self.dsp.full
        h, mid, state = path.step(x, self.states[phase], j // 4)
        self.states[phase] = state
        self.j += 1
        out = h if phase else mx.concatenate((mid, h), axis=-1)
        mx.eval(out, self.mel, state)
        v = np.asarray(out)[0, 0]
        return v[:1024], None if phase else v[1024:], np.asarray(x)[0, 0] if debug else None


class Detector:
    def __init__(self, dsp, params, rules):
        self.features = Features(dsp)
        self.head = LiveHead(params)
        self.gates = {ms: Gate(rule) for ms, rule in rules.items()}
        self.t = 0

    def push(self, block, debug=False):
        a, b, x = self.features.push(block, debug=debug)
        scores = self.head.step(a, b)
        self.t += 20
        alerts = {ms: g.step(scores, self.t) for ms, g in self.gates.items()}
        return scores, alerts, (a, b, x) if debug else None
