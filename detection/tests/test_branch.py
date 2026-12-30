from types import SimpleNamespace
import numpy as np
import pytest
import torch
from detection.branch_loss import divergence
from detection.branch_score import calibrate
from detection.direct import Incremental
from detection.head import Head, unpack


def test_teacher_loss_only_sees_unmasked():
    torch.manual_seed(81)
    student = torch.randn(2, 4, 3, 6).requires_grad_()
    target = student.detach().clone()
    labels = torch.zeros(2, 4, 3, dtype=torch.long)
    labels[0, 3] = -100
    target[0, 3] = 5
    weights = torch.tensor([0.52, 0.29, 0.19])
    assert abs(divergence(student, target, labels, weights).item()) < 1e-6
    target[1, 1, 0, 2] += 4
    loss = divergence(student, target, labels, weights)
    assert loss.item() > 0
    loss.backward()
    assert torch.count_nonzero(student.grad[0, 3]).item() == 0
    with pytest.raises(ValueError):
        calibrate(SimpleNamespace(rows=[{"split": "test"}]), None)


def test_branch_independent_of_layer_24_and_bounded():
    rng = np.random.default_rng(2456)
    q = rng.integers(-127, 127, size=(2, 45, 2, 1024), dtype=np.int8)
    scales = np.full((2, 45, 2, 1), 0.006, np.float16)
    net = Head(inputs=1024).eval()
    with torch.no_grad():
        x = unpack(q, scales, "cpu", 1024)
        expected = net(x)
        q[:, :, 1, :] = 0
        np.testing.assert_array_equal(expected, net(unpack(q, scales, "cpu", 1024)))
        assert x.shape == (2, 45, 1024)
        inc = Incremental({k: v.numpy() for k, v in net.state_dict().items()})
        pred = np.stack([inc.step(v) for v in x[0].numpy()])
        delta = expected[0, :, :, 1:] - expected[0, :, :, :1]
        np.testing.assert_allclose(pred, delta.numpy(), atol=2e-5, rtol=1e-5)
