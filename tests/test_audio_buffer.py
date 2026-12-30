import unittest

import numpy as np

from censor_poc.audio_buffer import DelayedAudioBuffer


class DelayedAudioBufferTests(unittest.TestCase):
    def test_releases_only_samples_older_than_delay(self) -> None:
        buffer = DelayedAudioBuffer(sample_rate=1_000, delay_ms=500)
        buffer.push(np.zeros(1_000, dtype=np.float32))
        self.assertEqual(len(buffer.pop_ready()), 500)
        self.assertAlmostEqual(buffer.playout_cursor_s, 0.5)

    def test_censor_applies_to_current_and_future_buffered_audio(self) -> None:
        buffer = DelayedAudioBuffer(sample_rate=1_000, delay_ms=500)
        buffer.push(np.zeros(1_000, dtype=np.float32))
        released = [buffer.pop_ready()]
        self.assertTrue(buffer.censor(0.7, 1.2, frequency_hz=100.0))
        buffer.push(np.zeros(300, dtype=np.float32))
        released.append(buffer.pop_ready())
        released.append(buffer.flush())
        output = np.concatenate(released)
        self.assertTrue(np.any(np.abs(output[700:1_200]) > 0.1))
        self.assertTrue(np.allclose(output[0:650], 0.0))

    def test_rejects_censor_for_already_released_audio(self) -> None:
        buffer = DelayedAudioBuffer(sample_rate=1_000, delay_ms=500)
        buffer.push(np.zeros(1_000, dtype=np.float32))
        buffer.pop_ready()
        self.assertFalse(buffer.censor(0.4, 0.8))


if __name__ == "__main__":
    unittest.main()
