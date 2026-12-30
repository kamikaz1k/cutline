"""Small synthetic tests. Never train on the Mac or load a development/test recording."""

import unittest

import torch

from detection.cadence.task import DetectorHead
from detection.depth import DEPTHS, LAYOUT
from detection.depth.fit import encode
from detection.nemotune.encoder import Layer
from detection.student.model import teach


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.01))

    def forward(self, x, pos, mask):
        assert mask.shape == (x.shape[1], x.shape[1])
        return 0.95 * x + self.bias + 0.01 * x.cumsum(1)


class TestDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_time_and_gradients(self):
        with torch.device("meta"):
            self.assertEqual(sum(p.numel() for p in Layer().parameters()), 25189376)
        torch.manual_seed(43117)
        for d in DEPTHS:
            split, taps = LAYOUT[d]
            self.assertTrue(
                split < min(taps) and len(set(taps)) == 4 and max(taps) == d
            )
            layers = torch.nn.ModuleList(Probe() for _ in range(d))
            head = DetectorHead(width=16).eval()
            times = (1, 2, 3, 4, 8, 13, 25, 30)
            x = torch.randn(1, 32, 1024).repeat(1 + len(times), 1, 1)
            for j, h in enumerate(times, 1):
                x[j, h:] = 0.0
            y = head(*encode(layers, x))
            self.assertEqual(y.shape, (len(times) + 1, 32, 15, 6))
            for j, h in enumerate(times, 1):
                torch.testing.assert_close(y[j, :h], y[0, :h], rtol=1e-5, atol=1e-5)
                self.assertGreater((y[j, h:] - y[0, h:]).abs().max().item(), 0.0001)
            y.square().mean().backward()
            self.assertTrue(all(layer.bias.grad.abs() > 0 for layer in layers))

    def test_teacher_clock_and_padding(self):
        torch.manual_seed(43117)
        pred = torch.randn(2, 16, 15, 6, requires_grad=True)
        target = torch.zeros(2, 16, 15, dtype=torch.long)
        target[0, 11:] = -100
        kind = torch.tensor([1, 2])
        weights = torch.ones(6)
        tasks = torch.ones(15) / 15
        old = torch.randn(2, 4, 3, 5)
        rapid = torch.randn(2, 16, 15, 5)
        a, b = (
            teach(name, pred, target, kind, weights, tasks, old, rapid)
            for name in ("original", "rapid")
        )
        both = teach("both", pred, target, kind, weights, tasks, old, rapid)
        torch.testing.assert_close(both, 0.5 * (a + b))
        a.backward(retain_graph=True)
        self.assertEqual(int(pred.grad[:, 1::4].abs().sum()), 0)
        self.assertEqual(int(pred.grad[:, :, :2].abs().sum()), 0)
        self.assertTrue(pred.grad[1, ::4, 2:5].abs().sum() > 0)
        both.backward()
        self.assertTrue(pred.grad[1, 1::4].abs().sum() > 0)
        self.assertEqual(int(pred.grad[0, 11:].abs().sum()), 0)


class TestRules(unittest.TestCase):
    def test_no_false_alert_trade(self):
        from detection.depth.controls import TARGETS
        from detection.depth.evaluate import acceptance
        from detection.student.shared import LIMITS

        for ms, (base, n, c) in LIMITS.items():

            def score(a=base, x=n, y=c, ms=ms):
                return acceptance(
                    ms, {"n": 938, "accepted": a, "ordinary": x, "confusable": y}
                )

            self.assertEqual(score(), {"within": True, "match": True, "retain": True})
            self.assertTrue(score(TARGETS[ms])["retain"])
            self.assertFalse(score(TARGETS[ms] - 1)["retain"])
            self.assertFalse(score(TARGETS[ms])["match"])
            self.assertTrue(score(base - 1)["within"])
            for failed in (score(938, n + 1, 0), score(938, 0, c + 1)):
                self.assertFalse(any(failed.values()))

    def test_fixed_architecture(self):
        from detection.depth.calibrate import TIERS, choose
        from detection.depth.package import TAGS
        from detection.student.shared import BUDGETS

        settings = []
        for tag in TAGS:
            for ms in BUDGETS:
                for tier in TIERS:
                    score = 6 if tier != "primary" else int(tag[1:3]) + int(tag[-2:])
                    metrics = {
                        "accepted": score,
                        "open": 0,
                        "pastMS": 0,
                        "ordinary": 0,
                        "confusable": 0,
                        "unmatched": 0,
                        "full": 0,
                        "extraMS": 0,
                        "ordinaryMS": 0,
                        "confusableMS": 0,
                    }
                    settings.append(
                        {"name": tag, "ms": ms, "tier": tier, "dev": metrics}
                    )
        chosen = choose(settings, TAGS)
        self.assertEqual(len(chosen["per_depth"]), 36)
        self.assertEqual(chosen["one_model"], "d16-e12")
        self.assertEqual(set(chosen["preferred"].values()), {"d16-e12"})

    def test_test_inputs_require_lock(self):
        from pathlib import Path
        from unittest.mock import patch

        from detection.depth.evaluate import locked

        with (
            patch(
                "detection.depth.evaluate.lockfile",
                return_value=Path("never-written-test.json"),
            ),
            self.assertRaises(FileNotFoundError),
        ):
            locked(4)

    def test_cost_resets_and_phoneme_allowance(self):
        import numpy as np

        from detection.cadence.score import Playback, scenario
        from detection.nemotune.precision import start_ms

        w = scenario(np.asarray([1, 1]), full=95.0, light=8.0)
        np.testing.assert_array_equal(w[:4], w[4:])
        self.assertEqual(start_ms(300, 8.0, 250, 10), 80)
        self.assertEqual(start_ms(300, 16.0, 250, 10), 90)
        d = Playback.__new__(Playback)
        d.hop = 20
        d.words = {0: [(1, 20, 420, 80)]}
        d.off = np.array([0])
        d.lens = np.array([80])
        d.rows = [
            {
                "kind": "target",
                "words": ["x"],
                "labels": [1],
                "samples": 25600,
                "times": [[20, 420]],
            }
        ]
        d.m = np.zeros((80, 15, 5), np.float32)
        d.hours = {"ordinary": 1, "confusable": 1}

        def score(wait):
            return d.playback({0: [[1, 300]]}, 250, 240, wait, grid=10)["stats"]

        self.assertEqual(
            (score(8.0)["full"], score(8.0)["accepted"], score(16.0)["accepted"]),
            (0, 1, 0),
        )
        d.words = {0: [(1, 20, 420, 20)]}
        self.assertEqual(score(8.0)["accepted"], 0)
