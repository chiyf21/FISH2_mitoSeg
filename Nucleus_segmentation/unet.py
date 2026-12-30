"""Lightweight 6-level 2D U-Net (UNet2D_L6) for 16 nm/px Fish2 nucleus segmentation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 Conv-BatchNorm-ReLU blocks preserving spatial size."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet2D_L6(nn.Module):
    """6-level 2D U-Net: encoder (32, 64, 128, 256, 512), bottleneck 512, 5x MaxPool."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1) -> None:
        super().__init__()
        channels = (32, 64, 128, 256, 512)
        self.encoders = nn.ModuleList()
        prev = in_channels
        for ch in channels:
            self.encoders.append(DoubleConv(prev, ch))
            prev = ch
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(channels[-1], channels[-1])

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_in = channels[-1]
        for skip_ch in reversed(channels):
            self.upconvs.append(nn.ConvTranspose2d(dec_in, skip_ch, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(skip_ch * 2, skip_ch))
            dec_in = skip_ch

        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bottleneck(h)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = dec(h)
        return self.head(h)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters())


def make_hann_window(window: int = 512, floor: float = 0.05) -> "np.ndarray":
    """Build normalized 2D Hann window w_1d = floor + (1 - floor) * hanning(window)."""
    w_1d = (floor + (1.0 - floor) * np.hanning(window)).astype(np.float32)
    return np.outer(w_1d, w_1d).astype(np.float32)


def starts_1d(length: int, window: int, stride: int) -> list[int]:
    """Cover [0, length) with full `window`-sized tiles stepping by `stride`."""
    if length <= window:
        return [0]
    coords = list(range(0, length - window, stride))
    last = length - window
    if not coords or coords[-1] != last:
        coords.append(last)
    return coords
