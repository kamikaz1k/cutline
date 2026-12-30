from __future__ import annotations

import numpy as np


class SilenceResetGate:
    """Emit one reset after a continuous quiet interval."""

    def __init__(
        self,
        sample_rate: int,
        *,
        threshold_db: float = -35.0,
        reset_after_ms: float = 350.0,
    ) -> None:
        self.threshold_db = threshold_db
        self.required_samples = int(sample_rate * reset_after_ms / 1000.0)
        self.quiet_samples = 0
        self._reset_emitted = False

    def observe(self, samples: np.ndarray) -> bool:
        if self.required_samples <= 0:
            return False
        values = np.asarray(samples, dtype=np.float32)
        rms = float(np.sqrt(np.mean(values * values) + 1e-12))
        dbfs = 20.0 * np.log10(rms)
        if dbfs < self.threshold_db:
            self.quiet_samples += len(values)
            if self.quiet_samples >= self.required_samples and not self._reset_emitted:
                self._reset_emitted = True
                return True
        else:
            self.quiet_samples = 0
            self._reset_emitted = False
        return False

