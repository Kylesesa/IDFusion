"""Color conversion used by training and inference."""

import torch


def rgb_to_ycbcr(rgb):
    """Split a batch of RGB images in [0, 1] into Y, Cb and Cr channels."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Expected RGB input of shape (B, 3, H, W).")
    red, green, blue = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = (0.299 * red + 0.587 * green + 0.114 * blue).clamp(0.0, 1.0)
    cr = ((red - y) * 0.713 + 0.5).clamp(0.0, 1.0)
    cb = ((blue - y) * 0.564 + 0.5).clamp(0.0, 1.0)
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    """Reconstruct RGB from fused luminance and the original visible chroma."""
    if y.ndim != 4 or y.size(1) != 1 or not (y.shape == cb.shape == cr.shape):
        raise ValueError("Expected Y, Cb and Cr with matching (B, 1, H, W) shapes.")

    # The rows of the conversion matrix correspond to Y, Cr and Cb, in that order.
    ycrcb = torch.cat([y, cr, cb], dim=1)
    batch, channels, height, width = ycrcb.shape
    flat = ycrcb.permute(0, 2, 3, 1).reshape(-1, 3)
    matrix = y.new_tensor([[1, 1, 1], [1.403, -0.714, 0], [0, -0.344, 1.773]])
    bias = y.new_tensor([0, -0.5, -0.5])
    output = (flat + bias).mm(matrix).view(batch, height, width, channels)
    return output.permute(0, 3, 1, 2).clamp(0, 1)
