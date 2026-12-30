"""Irreversible alerts from streaming subwords. No access to reference labels."""

from matchbox.vocabulary import LABEL


class Tracker:
    def __init__(self):
        self.open = ""
        self.fired = False
        self.early = []
        self.closed = []

    def _end(self, now):
        word = self.open.rstrip("'")
        if word in LABEL:
            if not self.fired:
                self.early.append([LABEL[word], now])
            self.closed.append([LABEL[word], now])
        self.open = ""
        self.fired = False

    def push(self, piece, now):
        for c in piece.lower().replace("’", "'"):
            if "a" <= c <= "z":
                # A longer word cannot match the vocabulary. Retain one extra
                # letter to distinguish a prefix from a complete word.
                if len(self.open) < 16:
                    self.open += c
            elif c == "'" and self.open and not self.open.endswith("'"):
                self.open += c
            else:
                self._end(now)
        if not self.fired and self.open in LABEL:
            self.early.append([LABEL[self.open], now])
            self.fired = True

    def finish(self, now):
        self._end(now)
        return dict(early=self.early, closed=self.closed)


def clock_ms(frame, chunk):
    # Mel hops every 10 ms, grouped by 8; the last frame needs right STFT support.
    # Charge the full chunk, then round up by one 20 ms input block.
    return (frame // chunk + 1) * chunk * 80 + 20


def steps(n):
    # Feed 640 ms of silence at end and round to the larger supported test step.
    # Neither the last partial chunk nor the silence is backdated to the end of speech.
    return 4 * ((n + 10240 + 5119) // 5120)


def recognize(ids, pieces, frames, chunk):
    gate = Tracker()
    for frame, token in ids:
        if not 0 <= frame < frames:
            raise ValueError("Token outside emitted frames")
        gate.push(pieces[token], clock_ms(frame, chunk))
    return gate.finish(clock_ms(frames - 1, chunk))
