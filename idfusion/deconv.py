"""Detail-enhanced convolution (DEConv) from DEA-Net."""

import torch
from torch import nn
from torch.nn import functional


class DifferenceKernel(nn.Module):
    """Convert a learned difference filter into a 3x3 convolution kernel."""

    def __init__(self, dim, kind):
        super().__init__()
        if kind not in ("central", "angular", "horizontal", "vertical"):
            raise ValueError(f"Unknown difference kernel: {kind}")
        self.kind = kind
        conv = nn.Conv1d if kind in ("horizontal", "vertical") else nn.Conv2d
        self.conv = conv(dim, dim, 3)

    def forward(self):
        weight = self.conv.weight
        if self.kind == "central":
            kernel = weight.flatten(2).clone()
            kernel[:, :, 4] -= weight.flatten(2).sum(dim=2)
        elif self.kind == "angular":
            flat = weight.flatten(2)
            # Pair each outer element with its predecessor around the center.
            kernel = flat - flat[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]
        else:
            zeros = torch.zeros_like(weight)
            axis = -1 if self.kind == "horizontal" else -2
            kernel = torch.stack((weight, zeros, -weight), dim=axis)
        return kernel.reshape(*weight.shape[:2], 3, 3), self.conv.bias


class DEConv(nn.Module):
    """Sum four difference kernels and one standard kernel before convolution."""

    def __init__(self, dim):
        super().__init__()
        self.conv1_1 = DifferenceKernel(dim, "central")
        self.conv1_2 = DifferenceKernel(dim, "horizontal")
        self.conv1_3 = DifferenceKernel(dim, "vertical")
        self.conv1_4 = DifferenceKernel(dim, "angular")
        self.conv1_5 = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        w1, b1 = self.conv1_1()
        w2, b2 = self.conv1_2()
        w3, b3 = self.conv1_3()
        w4, b4 = self.conv1_4()
        weight = w1 + w2 + w3 + w4 + self.conv1_5.weight
        bias = b1 + b2 + b3 + b4 + self.conv1_5.bias
        return functional.conv2d(x, weight, bias, padding=1)
