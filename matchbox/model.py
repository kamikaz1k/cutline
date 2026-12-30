"""MatchboxNet-3x1x64 v2 encoder, replacing clip pooling with dense logits.

The original filters are symmetric. Every prediction consumes exactly 109
MFCCs. A shift of the supervision target changes how much of that span falls
after the labelled instant. Streaming and training use only valid outputs.
"""

import hashlib
import io
import tarfile
from pathlib import Path

import torch
from torch import nn

from .vocabulary import CLASSES

HOP = 160
WINDOW = 400
RADIUS = 54
SPAN = 2 * RADIUS + 1
WEIGHTS = Path("models/training/matchbox.nemo")
CHECKSUM = "0697bff0f8b7cb77052a2c2204680b1f948c646664406a4121944880d0a54286"


def pretrained(file=WEIGHTS):
    if hashlib.sha256(file.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Wrong MatchboxNet checkpoint, use scripts/setup_matchbox.sh")
    with tarfile.open(file) as t:
        data = t.extractfile("./model_weights.ckpt").read()
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class MFCC(nn.Module):
    """Exact pretraining matrices. The timestamp is the Hann window center."""

    def __init__(self, state, normalize=False):
        super().__init__()
        self.normalize = normalize
        self.agc = False
        for name, key in (
            ("window", "MelSpectrogram.spectrogram.window"),
            ("mel", "MelSpectrogram.mel_scale.fb"),
            ("dct", "dct_mat"),
        ):
            self.register_buffer(name, state["preprocessor.featurizer." + key])

    def multiview(self):
        # Slightly warp the Mel filters instead of resampling PCM. No
        # time shift: all six views refer to the same original frame.
        bins = torch.arange(257)
        banks = []
        for ratio in (1.0, 0.94, 1.06):
            src = (bins * ratio).clamp(0, 256)
            mix = (src - src.floor())[:, None]
            bank = self.mel[src.floor().long()] * (1 - mix) + self.mel[src.ceil().long()] * mix
            banks.extend([bank, bank * 4.0])
        self.mel = torch.stack(banks)
        return self

    def forward(self, samples):
        # The FFT is padded to 512. Shifting a zero-padded window by 56 samples
        # changes phase only, so no extra source lookahead is needed.
        frames = samples.unfold(-1, WINDOW, HOP)
        if self.normalize:
            # Keep a modest floor so quiet background never gets unlimited gain.
            frames = frames - frames.mean(-1, keepdim=True)
            frames = frames * (0.05 * torch.rsqrt(frames.square().mean(-1, keepdim=True) + 0.005**2))
        spectrum = torch.fft.rfft(frames * self.window, n=512)
        power = spectrum.real.square() + spectrum.imag.square()
        return (torch.log(power @ self.mel + 1e-6) @ self.dct).transpose(-2, -1)


def conv(in_dim, out_dim, k, dilation=1, groups=1):
    return nn.Conv1d(
        in_dim, out_dim, k, padding=(k // 2) * dilation, dilation=dilation, groups=groups, bias=False
    )


class Block(nn.Module):
    def __init__(self, a, b, k, d, residual):
        super().__init__()
        layers = [conv(a, a, k, d, a)] if k > 1 else []
        self.main = nn.Sequential(*layers, conv(a, b, 1), nn.BatchNorm1d(b, eps=1e-3))
        self.skip = nn.Sequential(conv(a, b, 1), nn.BatchNorm1d(b, eps=1e-3)) if residual else None

    def forward(self, x):
        y = self.main(x)
        if self.skip is not None:
            y = y + self.skip(x)
        return torch.relu(y)


class Matchbox(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            Block(64, 128, 11, 1, False),
            Block(128, 64, 13, 1, True),
            Block(64, 64, 15, 1, True),
            Block(64, 64, 17, 1, True),
            Block(64, 128, 29, 2, False),
            Block(128, 128, 1, 1, False),
        )
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(128, len(CLASSES), 1))

    def initialize(self, state):
        enc = {}
        for key, value in state.items():
            if key.startswith("encoder.encoder."):
                key = key.removeprefix("encoder.encoder.").replace(".conv.", ".")
                enc[key.replace(".mconv.", ".main.").replace(".res.0.", ".skip.")] = value
        self.blocks.load_state_dict(enc, strict=True)

    def forward(self, x):
        return self.head(self.blocks(x)[:, :, RADIUS:-RADIUS])


def restore(path, views=1):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise ValueError("Vocabulary mismatch")
    model = Matchbox()
    model.load_state_dict(ckpt["weights"])
    front = MFCC(
        {"preprocessor.featurizer." + k: v for k, v in ckpt["frontend"].items()},
        ckpt.get("normalize", False),
    )
    front.agc = ckpt.get("agc", False)
    if views == 6:
        front.multiview()
    elif views != 1:
        raise ValueError("Available view counts are 1 or 6")
    return model.eval(), front, ckpt["right"]
