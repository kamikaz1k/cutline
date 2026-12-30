"""Incremental 80 ms attention. Project the new frame once and reuse earlier keys/values."""

import mlx.core as mx
from mlx import nn


class CachedEncoder:
    """Static shapes at startup and in steady state. Each call returns two causal taps."""

    def __init__(self, model, intermediate_layers=(16,)):
        block = model.encoder
        self.layers = block.layers
        self.intermediate_layers = tuple(intermediate_layers)
        if (
            not self.intermediate_layers
            or self.intermediate_layers != tuple(sorted(set(self.intermediate_layers)))
            or min(self.intermediate_layers) < 1
            or max(self.intermediate_layers) > len(self.layers)
        ):
            raise ValueError("Expected ordered, unique intermediate speech layer numbers")
        if len(self.layers) not in (16, 24) or block.args.conv_kernel_size != 9:
            raise ValueError("Unexpected streaming encoder")
        # For one query the relative shift is identity and the 57 distances
        # are always 56,55,...,0. Mask nonexistent keys during warmup.
        pos = block.pos_enc.pos_emb_for(57, mx.float16)[:, :57]
        self.pos = [
            layer.self_attn.linear_pos(pos).reshape(1, 57, 8, 128).transpose(0, 2, 1, 3)
            for layer in self.layers
        ]
        self.masks = [
            mx.where(mx.arange(57) < 56 - i, -mx.inf, 0).astype(mx.float16)[None, None, None]
            for i in range(57)
        ]
        mx.eval(self.pos, self.masks)
        self.call = mx.compile(self._call)

    def empty(self):
        return [
            (
                mx.zeros((1, 8, 56, 128), mx.float16),
                mx.zeros((1, 8, 56, 128), mx.float16),
                mx.zeros((1, 8, 1024), mx.float16),
            )
            for _ in self.layers
        ]

    def _call(self, h, state, mask):
        new = []
        tapped = []
        for i, layer in enumerate(self.layers):
            oldk, oldv, oldc = state[i]
            a = layer.self_attn
            y = h + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(h))
            x = layer.norm_self_att(y)
            query = a.linear_q(x).reshape(1, 1, 8, 128)
            q = (query + a.pos_bias_u).transpose(0, 2, 1, 3)
            rel = (query + a.pos_bias_v).transpose(0, 2, 1, 3)
            k = mx.concatenate([oldk, a.linear_k(x).reshape(1, 8, 1, 128)], axis=2)
            v = mx.concatenate([oldv, a.linear_v(x).reshape(1, 8, 1, 128)], axis=2)
            bias = mx.matmul(rel, self.pos[i].swapaxes(-2, -1)) * a.scale
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=a.scale, mask=bias + mask)
            y = y + a.linear_out(att.reshape((1, 1, 1024)))
            conv = layer.conv
            z = nn.glu(conv.pointwise_conv1(layer.norm_conv(y)), axis=-1)
            ctx = mx.concatenate([oldc, z], axis=1)
            value = conv.activation(conv.batch_norm(conv.depthwise_conv(ctx)))
            y = y + conv.pointwise_conv2(value)
            h = layer.norm_out(y + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(y)))
            if i + 1 in self.intermediate_layers:
                tapped.append(h)
            new.append((k[:, :, 1:], v[:, :, 1:], ctx[:, 1:]))
        intermediate = tapped[0] if len(tapped) == 1 else mx.concatenate(tapped, axis=-1)
        return h, intermediate, new

    def step(self, x, previous, frame):
        if x.shape != (1, 1, 1024):
            raise ValueError("Only single stream, one encoder frame")
        state = previous if previous is not None else self.empty()
        return self.call(x, state, self.masks[min(56, frame)])
