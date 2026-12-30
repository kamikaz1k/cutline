"""A small CPU streaming head using the system BLAS. Test and dev use identical kernels."""

import ctypes
import platform
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

from ..bird_io import digest
from .common import OUT

SOURCE = Path(__file__).with_name("step.c")
CHANNELS = (40, 1920, 112)
MASK = {"direct": 2, "scores": 1, "taps": 3, "spectrum": 5, "all": 7}
WIDTH = 160
HEADS = 12


@cache
def build():
    mac = platform.system() == "Darwin"
    target = OUT / ("step-" + digest(SOURCE)[:12] + (".dylib" if mac else ".so"))
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        flags = (
            ["-dynamiclib", "-framework", "Accelerate"]
            if mac
            else ["-shared", "-fPIC", "-lblas", "-lm"]
        )
        pending = target.with_suffix(".pending")
        subprocess.run(
            ["cc", "-std=c11", "-O3", "-Wall", "-Wextra", str(SOURCE), *flags, "-o", str(pending)],
            check=True,
        )
        pending.replace(target)
    fn = ctypes.CDLL(str(target.resolve())).updates
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [
        pointer,
        integer,
        integer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        integer,
        pointer,
    ]
    fn.restype = None
    return fn


def compact(p, variant):
    """Validate the whole state dictionary before passing a flat float buffer to the kernel."""
    mask = MASK[variant]
    size = sum(CHANNELS)
    use = np.repeat([(mask & (1 << j)) > 0 for j in range(3)], CHANNELS)
    parts = []
    seen = set()

    def checked(key, shape):
        a = p[key]
        if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid state entry " + key)
        seen.add(key)
        return a

    for key in ("mean", "scale"):
        stat = checked(key, (size,))
        if key == "scale" and not np.array_equal(stat != 0, use):
            raise ValueError("Variant mask disagrees with checkpoint")
        parts.append(stat[use])
    parts.extend(
        [checked("project.weight", (WIDTH, size))[:, use], checked("project.bias", (WIDTH,))]
    )

    def layer(key, rows, cols=0):
        shape = (rows, cols) if cols else (rows,)
        parts.extend([checked(key + ".weight", shape), checked(key + ".bias", (rows,))])

    for i in range(3):
        stem = f"blocks.{i}."
        layer(stem + "norm", WIDTH)
        layer(stem + "mix", WIDTH, 3 * WIDTH)
        layer(stem + "finish", WIDTH, WIDTH)
    layer("norm", WIDTH)
    layer("out", HEADS * 6, WIDTH)
    if set(p.keys()) != seen:
        raise ValueError("Unexpected weights")
    return np.concatenate([a.ravel() for a in parts]), int(use.sum())


def contiguous(a, shape, dtype):
    if a.shape != shape or a.dtype != np.dtype(dtype):
        raise ValueError("Unexpected array or shape")
    return np.ascontiguousarray(a)


class Stream:
    def __init__(self, p, variant):
        self.variant = variant
        self.mask = MASK[variant]
        self.p, self.cols = compact(p, variant)
        self.history = np.zeros((14, WIDTH), np.float32)
        self.fn = build()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as p:
            return cls(p, path.stem.split("-")[0])

    def reset(self):
        self.history.fill(0.0)

    def push(self, m, x, sound=None, timing=False):
        """Update the same state one or many times, never looking into the next update."""
        n = len(m)
        if n <= 0 or n > 1_000_000:
            raise ValueError("Invalid number of updates")
        m = contiguous(m, (n, 8, 5), "f")
        x = contiguous(x, (n, 1920), "i1")
        if self.mask & 4:
            if sound is None:
                raise ValueError("Missing spectral features")
            sound = contiguous(sound, (n, 112), "i1")
        else:
            sound = None
        out = np.empty((n, HEADS, 5), np.float32)
        costs = np.empty(n, np.float32) if timing else None
        self.fn(
            self.p.ctypes.data,
            self.mask,
            self.cols,
            m.ctypes.data,
            x.ctypes.data,
            sound.ctypes.data if sound is not None else None,
            self.history.ctypes.data,
            out.ctypes.data,
            n,
            costs.ctypes.data if timing else None,
        )
        return out, costs
