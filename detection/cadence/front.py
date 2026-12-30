"""Four staggered calls to the original causal 80 ms convolutional front end."""

import numpy as np

GROUP = 32


def quantize(x):
    """Each scale uses 32 channels from the current tick. Never pool over time."""
    z = np.asarray(x, dtype=np.float32).reshape(*x.shape[:-1], -1, GROUP)
    scale = (np.maximum(abs(z).max(axis=-1), 0.001) / 127).astype(np.float16)
    q = np.rint(z / scale[..., None]).clip(-127, 127).astype(np.int8).reshape(x.shape)
    return q, scale


def dequantize(q, s):
    assert q.shape[-1] == 1024 and s.shape == (*q.shape[:-1], 1024 // GROUP)
    return (
        (q.reshape(*s.shape, GROUP).astype(np.float32) * s[..., None])
        .reshape(q.shape)
        .astype(np.float16)
    )


def front(net, mel, n):
    """Taps at 20/40/60/80 ms and every subsequent 20 ms. First tick sees one mel frame.

    Mel centers are 10 ms apart. Their support ends at most 16 ms later.
    Each phase drops zero to six initial frames before causal subsampling.
    The final included frame is at index 8*n-2. All later input is excluded.
    """
    import mlx.core as mx

    assert mel.shape[1:] == (8 * n, 128)
    size = 8 * n - 7
    layers = mx.stack([mel[:, 2 * p : 2 * p + size] for p in range(4)], axis=1)
    x = layers.reshape(-1, size, 128)
    # Run the same layers without asking MLX to synchronize for unused lengths.
    pre = net.encoder.pre_encode
    x = x[..., None]
    for i, layer in enumerate(pre.conv):
        if i in (0, 2, 5):
            x = mx.pad(x, ((0, 0), (2, 1), (2, 1), (0, 0)))
        x = layer(x)
    b, t, f, c = x.shape
    assert t >= n
    h = pre.out(x[:, :n].transpose(0, 1, 3, 2).reshape(b, n, c * f))
    return h.reshape(-1, 4, n, 1024).transpose(0, 2, 1, 3).reshape(-1, 4 * n, 1024)
