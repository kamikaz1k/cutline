"""Offline first-phoneme alignment in the pinned Python 3.11 environment."""

import json
import sys

import numpy as np

from matchbox.vocabulary import LABEL
from ..phone_alignment import SETTINGS, isolate


def main():
    from pocketsphinx import Decoder

    decoder = Decoder(**SETTINGS)
    pipe = sys.stdin.buffer
    for header in iter(pipe.readline, b""):
        word, n = json.loads(header)
        assert word in LABEL and 0 < n <= 22500
        pcm = np.frombuffer(pipe.read(n*2), "<i2")
        assert len(pcm) == n and n%16 == 0
        print(json.dumps(isolate(decoder,pcm,word,0,n//16)),flush=True)


if __name__ == "__main__":
    main()
