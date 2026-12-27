"""Parallel Swin and detail-enhanced branches for luminance fusion."""

import torch
from torch import nn

from .cbam import CBAMBlock
from .deconv import DEConv
from .swin import SwinFusion


class ConvLayer(nn.Module):
    """Apply reflection padding, convolution, BatchNorm and an activation."""

    def __init__(self, in_channels, out_channels, kernel_size, output=False):
        super().__init__()
        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.output = output
        self.activation = nn.Tanh() if output else nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.activation(self.batch_norm(self.conv2d(self.pad(x))))
        return x / 2 + 0.5 if self.output else x


class DEBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ConvLayer(1, 32, 3)
        self.conv2 = DEConv(32)
        self.conv3 = ConvLayer(32, 32, 3)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv3(torch.relu(self.conv2(x)) + x)


class LowFrequencyBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.tf_bk1 = SwinFusion()
        self.tf_bk2 = SwinFusion()

    def forward(self, visible, infrared):
        # Run infrared first to preserve the order of stochastic depth samples.
        ir = self.tf_bk1(infrared)
        vi = self.tf_bk2(visible)
        return vi, ir


class HighFrequencyBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.C_ir = DEBlock()
        self.C_vi = DEBlock()

    def forward(self, visible, infrared):
        return self.C_vi(visible), self.C_ir(infrared)


class Decoder(nn.Module):
    """Fuse the two modalities within each branch, then reconstruct luminance."""

    def __init__(self):
        super().__init__()
        self.cbam1 = CBAMBlock(channel=96, reduction=12, kernel_size=17)
        self.cbam2 = CBAMBlock(channel=96, reduction=12, kernel_size=17)
        self.cbam3 = CBAMBlock(channel=32, reduction=4, kernel_size=5)
        self.cbam4 = CBAMBlock(channel=32, reduction=4, kernel_size=5)
        self.conv1_1 = ConvLayer(64, 64, 1)
        self.conv2_1 = ConvLayer(192, 64, 1)
        self.conv1 = ConvLayer(64, 64, 3)
        self.conv2 = ConvLayer(64, 32, 3)
        self.conv3 = ConvLayer(32, 16, 3)
        self.conv4 = ConvLayer(16, 1, 1, output=True)

    def forward(self, low_vi, low_ir, high_vi, high_ir):
        low = torch.cat([self.cbam1(low_vi), self.cbam2(low_ir)], dim=1)
        high = torch.cat([self.cbam3(high_vi), self.cbam4(high_ir)], dim=1)
        features = self.conv1_1(high) + self.conv2_1(low)
        features = self.conv1(features)
        features = self.conv2(features)
        features = self.conv3(features)
        return self.conv4(features)


class Generator(nn.Module):
    """Map two aligned (B, 1, H, W) inputs to fused luminance in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.T_en = LowFrequencyBranch()
        self.C_en = HighFrequencyBranch()
        self.decoder = Decoder()

    def forward(self, visible_y, infrared):
        if visible_y.ndim != 4 or visible_y.size(1) != 1 or visible_y.shape != infrared.shape:
            raise ValueError(
                "Expected aligned visible Y and infrared tensors of shape (B, 1, H, W)."
            )
        low_vi, low_ir = self.T_en(visible_y, infrared)
        high_vi, high_ir = self.C_en(visible_y, infrared)
        return self.decoder(low_vi, low_ir, high_vi, high_ir)


# Keep the original class name available to existing callers.
Generator_cf = Generator
