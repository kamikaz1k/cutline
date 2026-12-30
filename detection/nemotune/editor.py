"""Allow mutes on either half of the 20 ms output block. Detector cadence stays at 80 ms."""

from ..bird_edit import Editor


class HalfBlockEditor(Editor):
    """The original PCM queue and guard with 10 ms edit granularity."""

    def push(self, pcm, t, event, scores, compute_ns):
        assert len(pcm) % 2 == 0 and compute_ns >= 0
        self.buffer.extend(pcm)
        self.peak_bytes = max(self.peak_bytes, len(self.buffer))
        self.ready_ns = max(t * 1_000_000, self.ready_ns) + compute_ns
        earliest = self.ready_ns + (20 - self.delay) * 1_000_000
        left = max(0, (earliest + 9_999_999) // 10_000_000 * 10)
        assert left * 16 >= self.sent and left * 1_000_000 >= earliest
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
            if left < end:
                self.spans.append((left, end))
            if not fixed and left <= end:
                pending.append((label, t, end))
        self.watch = pending
        self.flush(max(0, t - self.delay) * 16)
