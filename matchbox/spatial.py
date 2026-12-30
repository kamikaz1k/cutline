"""Use a fixed NxCxViewsxT tensor inside the encoder for Core ML."""

import torch
from torch import nn


def lift(block):
    for name, layer in block.named_children():
        if isinstance(layer, nn.Conv1d):
            conv = nn.Conv2d(
                layer.in_channels,
                layer.out_channels,
                (1, layer.kernel_size[0]),
                padding=(0, layer.padding[0]),
                dilation=(1, layer.dilation[0]),
                groups=layer.groups,
                bias=layer.bias is not None,
            )
            conv.weight.data.copy_(layer.weight.detach().unsqueeze(2))
            if layer.bias is not None:
                conv.bias.data.copy_(layer.bias.detach())
            setattr(block, name, conv)
        elif isinstance(layer, nn.BatchNorm1d):
            bn = nn.BatchNorm2d(layer.num_features, eps=layer.eps)
            bn.load_state_dict(layer.state_dict())
            setattr(block, name, bn)
        else:
            lift(layer)


class TiledFilter(nn.Module):
    """Factor wide depthwise kernels into a sum of smaller valid convolutions."""

    def __init__(self, conv):
        super().__init__()
        self.parts = nn.ModuleList()
        self.offsets = []
        k = conv.kernel_size[1]
        d = conv.dilation[1]
        step = 11 if d == 1 else 6
        for begin in range(0, k, step):
            end = min(begin + step, k)
            f = nn.Conv2d(
                conv.in_channels,
                conv.out_channels,
                (1, end - begin),
                dilation=(1, d),
                groups=conv.groups,
                bias=False,
            )
            f.weight.data.copy_(conv.weight.detach()[:, :, :, begin:end])
            self.parts.append(f)
            self.offsets.append((begin * d, (k - end) * d))

    def forward(self, x):
        result = None
        for (a, b), f in zip(self.offsets, self.parts):
            y = f(x[:, :, :, a:-b] if b else x[:, :, :, a:])
            result = y if result is None else result + y
        return result


class Valid(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.blocks = model.blocks
        self.head = model.head
        lift(self)
        self.cut = []
        for layer in self.blocks:
            conv = layer.main[0]
            k = conv.kernel_size[1]
            self.cut.append(conv.dilation[1] * (k // 2))
            if k > 13:
                layer.main[0] = TiledFilter(conv)
            else:
                conv.padding = (0, 0)

    def forward(self, x):
        y = x
        for m, cut in zip(self.blocks, self.cut):
            out = m.main(y)
            if m.skip is not None:
                out = out + m.skip(y[:, :, :, cut:-cut])
            y = torch.relu(out)
        return self.head(y).mean(2)
