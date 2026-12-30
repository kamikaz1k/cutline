"""Teacher outputs aligned to the same cached training frames as the shortened encoder."""

import torch
from torch.nn import functional as F

from .distill import open_archive, fingerprint
from .states import index_batch


def divergence(student, teacher, y, horizons):
    if student.shape != teacher.shape or y.shape != student.shape[:-1]:
        raise ValueError("Misaligned teacher logits")
    t = 2.0
    target = F.log_softmax(teacher.float() / t, dim=-1)
    predicted = F.log_softmax(student / t, dim=-1)
    d = (target.exp() * (target - predicted)).sum(-1) * t**2
    mask = (y != -100).float()
    return (d * mask * (1 + 3 * (y > 0).float()) * horizons).sum() / mask[..., 0].sum().clamp_min(1)


class Teaching:
    def __init__(self, data):
        self.read = open_archive(data)
        self.fingerprint = fingerprint()
        self.owners = {off: (i, n) for i, (_, n, off) in enumerate(data.shards)}

    def kl(self, offset, student, labels, horizons):
        i, lengths = self.owners[offset]
        logits, _ = self.read(i)
        index, _ = index_batch(lengths)
        teacher = torch.from_numpy(logits[index]).to(student.device)
        return divergence(student, teacher, labels, horizons)
