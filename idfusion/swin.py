# Adapted from SwinIR: Image Restoration Using Swin Transformer.
# Originally written by Ze Liu, modified by Jingyun Liang.
# https://arxiv.org/abs/2108.10257

import torch
from torch import nn
from torch.nn import functional
from torchvision.ops import StochasticDepth


def window_partition(x, size):
    """Split (B, H, W, C) features into batches of flattened square windows."""
    b, h, w, c = x.shape
    x = x.view(b, h // size, size, w // size, size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, size * size, c)


def window_reverse(windows, size, h, w):
    """Reassemble the windows in their original spatial order."""
    x = windows.view(-1, h // size, w // size, size, size, windows.shape[-1])
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, h, w, windows.shape[-1])


def shifted_mask(x, size):
    """Block attention between regions joined only by the cyclic shift."""
    h, w = x.shape[-2:]
    regions = x.new_zeros(1, h, w, 1)
    shift = size // 2
    slices = (slice(0, -size), slice(-size, -shift), slice(-shift, None))
    for row, rows in enumerate(slices):
        for col, cols in enumerate(slices):
            regions[:, rows, cols, :] = row * 3 + col
    windows = window_partition(regions, size).squeeze(-1)
    mask = windows.unsqueeze(1) - windows.unsqueeze(2)
    return mask.masked_fill_(mask != 0, -100.0)


class WindowAttention(nn.Module):
    """Multi-head self-attention with a learned relative position bias."""

    def __init__(self, dim, size, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.relative_position_bias_table = nn.Parameter(
            torch.empty((2 * size - 1) ** 2, heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        # Position indices depend only on window size and can be rebuilt at load time.
        axis = torch.arange(size)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij")).flatten(1)
        offsets = coords[:, :, None] - coords[:, None, :] + size - 1
        index = offsets[0] * (2 * size - 1) + offsets[1]
        self.register_buffer("relative_position_index", index, persistent=False)

    def forward(self, x, mask):
        num_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(num_windows, tokens, 3, self.heads, channels // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index]
        attention = attention + bias.permute(2, 0, 1).contiguous()
        if mask is not None:
            # Share each spatial mask across the batch and all attention heads.
            attention = attention.view(-1, mask.size(0), self.heads, tokens, tokens)
            attention = (attention + mask[:, None]).flatten(0, 1)
        x = attention.softmax(dim=-1) @ v
        x = x.transpose(1, 2).reshape(num_windows, tokens, channels)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x):
        return self.fc2(functional.gelu(self.fc1(x)))


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, size, heads, shift, drop_path):
        super().__init__()
        self.size = size
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, size, heads)
        self.drop_path = StochasticDepth(drop_path, mode="row")
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)

    def forward(self, x, h, w, mask):
        shortcut = x
        x = self.norm1(x).view(x.size(0), h, w, -1)
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(1, 2))
        windows = self.attn(window_partition(x, self.size), mask if self.shift else None)
        x = window_reverse(windows, self.size, h, w)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), dims=(1, 2))
        x = shortcut + self.drop_path(x.flatten(1, 2))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class BasicLayer(nn.Module):
    def __init__(self, dim, size, heads, rates):
        super().__init__()
        self.blocks = nn.ModuleList(
            SwinTransformerBlock(dim, size, heads, size // 2 if i % 2 else 0, rate)
            for i, rate in enumerate(rates)
        )

    def forward(self, x, h, w, mask):
        for block in self.blocks:
            x = block(x, h, w, mask)
        return x


class RSTB(nn.Module):
    """Residual group of alternating regular and shifted Swin blocks."""

    def __init__(self, dim, size, heads, rates):
        super().__init__()
        self.residual_group = BasicLayer(dim, size, heads, rates)

    def forward(self, x, h, w, mask):
        return self.residual_group(x, h, w, mask) + x


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.flatten(2).transpose(1, 2))


class SwinFusion(nn.Module):
    """Extract features for one modality with two groups of six Swin blocks."""

    def __init__(self, dim=96, window_size=8, heads=6):
        super().__init__()
        self.window_size = window_size
        self.conv_first1_A = nn.Conv2d(1, dim // 2, 3, padding=1)
        self.conv_first2_A = nn.Conv2d(dim // 2, dim, 3, padding=1)
        self.patch_embed = PatchEmbed(dim)
        rates = torch.linspace(0, 0.1, 12).tolist()
        self.layers_Ex_A = nn.ModuleList(
            [
                RSTB(dim, window_size, heads, rates[:6]),
                RSTB(dim, window_size, heads, rates[6:]),
            ]
        )
        self.norm_Ex_A = nn.LayerNorm(dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        height, width = x.shape[-2:]
        size = self.window_size
        pad_h, pad_w = -height % size, -width % size
        if pad_h >= height or pad_w >= width:
            raise ValueError(
                f"Image of size {height} x {width} is too small for reflection padding."
            )
        x = functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        h, w = x.shape[-2:]
        mask = shifted_mask(x, size)
        x = functional.leaky_relu(self.conv_first1_A(x), 0.2)
        x = functional.leaky_relu(self.conv_first2_A(x), 0.2)
        x = self.patch_embed(x)
        for layer in self.layers_Ex_A:
            x = layer(x, h, w, mask)
        x = self.norm_Ex_A(x).transpose(1, 2).reshape(x.size(0), -1, h, w)
        return x[:, :, :height, :width]
