import unittest

import numpy as np

from censor_poc.segmentation import SilenceResetGate


class SilenceResetGateTests(unittest.TestCase):
    def test_emits_once_per_silence_interval(self) -> None:
        gate = SilenceResetGate(1_000, threshold_db=-35, reset_after_ms=300)
        quiet = np.zeros(100, dtype=np.float32)
        self.assertFalse(gate.observe(quiet))
        self.assertFalse(gate.observe(quiet))
        self.assertTrue(gate.observe(quiet))
        self.assertFalse(gate.observe(quiet))

    def test_speech_rearms_gate(self) -> None:
        gate = SilenceResetGate(1_000, threshold_db=-35, reset_after_ms=200)
        quiet = np.zeros(100, dtype=np.float32)
        speech = np.full(100, 0.1, dtype=np.float32)
        self.assertFalse(gate.observe(quiet))
        self.assertTrue(gate.observe(quiet))
        self.assertFalse(gate.observe(speech))
        self.assertFalse(gate.observe(quiet))
        self.assertTrue(gate.observe(quiet))

    def test_zero_duration_disables_reset(self) -> None:
        gate = SilenceResetGate(1_000, reset_after_ms=0)
        self.assertFalse(gate.observe(np.zeros(1_000, dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()

