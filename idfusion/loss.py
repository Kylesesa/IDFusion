import torch
from torch import nn

from .ms_ssim import MultiScaleSSIM


class FusionLoss(nn.Module):
    """Combine illumination-weighted L1 loss and two MS-SSIM terms."""

    def __init__(self, gamma=0.4, eps=1e-6):
        super().__init__()
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if not 0 < eps <= 1:
            raise ValueError("eps must be in (0, 1]")
        self.gamma = gamma
        self.eps = eps
        self.ms_ssim = MultiScaleSSIM()

    def weights(self, illumination):
        """Normalize each crop independently and return visible and infrared weights."""
        minimum = illumination.amin(dim=(-2, -1), keepdim=True)
        maximum = illumination.amax(dim=(-2, -1), keepdim=True)
        normalized = (illumination - minimum) / (maximum - minimum).clamp_min(self.eps)
        visible = (torch.log10(normalized.clamp(self.eps, 1)) + 1).clamp_min(self.gamma)
        infrared = 1 + self.gamma - visible
        return visible, infrared

    def forward(self, enhanced_y, infrared, fused, illumination):
        if not (enhanced_y.shape == infrared.shape == fused.shape == illumination.shape):
            raise ValueError("Fusion inputs and illumination must have identical shapes.")

        w_vi, w_ir = self.weights(illumination)
        intensity = (w_vi * (fused - enhanced_y).abs()).mean()
        intensity = intensity + (w_ir * (fused - infrared).abs()).mean()
        structure = (1 - self.ms_ssim(enhanced_y, fused)) + (1 - self.ms_ssim(infrared, fused))
        return intensity + structure, intensity, structure
