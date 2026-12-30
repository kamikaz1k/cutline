"""Bounded PCM16 edit buffer for live alerts. No transcripts or word times."""


class Editor:
    def __init__(self, write, delay, extension=240):
        if delay not in (100, 250, 500):
            raise ValueError("Supported playback delays are 100, 250 and 500 ms")
        self.write = write
        self.delay = delay
        self.extension = extension
        self.buffer = bytearray()
        self.sent = 0
        self.ready_ns = 0
        self.spans = []
        self.watch = []
        self.peak_bytes = 0

    def push(self, pcm, t, event, scores, compute_ns):
        """Account for the serial queue and 20 ms guard before changing any PCM."""
        assert len(pcm) % 2 == 0 and compute_ns >= 0
        self.buffer.extend(pcm)
        self.peak_bytes = max(self.peak_bytes, len(self.buffer))
        self.ready_ns = max(t * 1_000_000, self.ready_ns) + compute_ns
        earliest = self.ready_ns + (20 - self.delay) * 1_000_000
        left = max(0, (earliest + 19_999_999) // 20_000_000 * 20)
        assert left * 16 >= self.sent
        pending = []
        for label, heard, end in self.watch:
            if t > heard + 400 or left > end:
                continue
            if float(scores[5, label - 1]) >= self.extension["threshold"]:
                new = t + self.extension["padding"]
                if new > end:
                    self.spans.append((end, new))
                    end = new
            pending.append((label, heard, end))
        if event:
            label, heard = event
            assert heard == t
            fixed = isinstance(self.extension, int)
            end = t + (self.extension if fixed else 240)
            if end > left:
                self.spans.append((left, end))
                if not fixed:
                    pending.append((label, heard, end))
        self.watch = pending
        # Every subsequent edit is too late to change audio already released here.
        self.flush(max(0, t - self.delay) * 16)

    def flush(self, until):
        stop = min(until, self.sent + len(self.buffer) // 2)
        n = (stop - self.sent) * 2
        if n <= 0:
            return
        for a, b in self.spans:
            left = max(a * 16, self.sent)
            right = min(b * 16, stop)
            if right > left:
                self.buffer[(left - self.sent) * 2 : (right - self.sent) * 2] = bytes(
                    (right - left) * 2
                )
        self.write(bytes(self.buffer[:n]))
        del self.buffer[:n]
        self.spans = [iv for iv in self.spans if iv[1] * 16 > stop]
        self.sent = stop

    def finish(self):
        self.flush(self.sent + len(self.buffer) // 2)
        assert not self.buffer
