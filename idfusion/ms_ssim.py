# Copyright 2020 by Gongfan Fang, Zhejiang University.
# All rights reserved.
# Adapted for single-channel luminance images.

import torch
from torch import nn
from torch.nn import functional


class MultiScaleSSIM(nn.Module):
    """Five-scale structural similarity for luminance images in [0, 1]."""

    def __init__(self):
        super().__init__()
        axis = torch.arange(-5, 6, dtype=torch.float32)
        kernel = torch.exp(-axis.square() / (2 * 1.5**2))
        self.register_buffer("window", (kernel / kernel.sum()).view(1, 1, 1, 11))
        self.register_buffer("weights", torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]))

    def blur(self, x):
        x = functional.conv2d(x, self.window.transpose(2, 3))
        return functional.conv2d(x, self.window)

    def forward(self, x, y):
        if x.ndim != 4 or x.size(1) != 1 or x.shape != y.shape:
            raise ValueError("MS-SSIM expects matching (B, 1, H, W) tensors.")
        # The 11-pixel Gaussian window must fit after four downsampling steps.
        if min(x.shape[-2:]) <= 160:
            raise ValueError("Five-scale MS-SSIM requires both dimensions to exceed 160.")
        scores = []
        for level in range(len(self.weights)):
            mx, my = self.blur(x), self.blur(y)
            vx = self.blur(x * x) - mx.square()
            vy = self.blur(y * y) - my.square()
            cov = self.blur(x * y) - mx * my
            score = (2 * cov + 0.03**2) / (vx + vy + 0.03**2)
            if level == len(self.weights) - 1:
                # Only the coarsest scale contributes the luminance term.
                luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
                score = luminance * score
            else:
                padding = (x.size(-2) % 2, x.size(-1) % 2)
                x = functional.avg_pool2d(x, 2, padding=padding)
                y = functional.avg_pool2d(y, 2, padding=padding)
            scores.append(score.flatten(2).mean(-1).relu())
        scores = torch.stack(scores) + 1e-8
        return (scores ** self.weights.view(-1, 1, 1)).prod(dim=0).mean()


MS_SSIM = MultiScaleSSIM
