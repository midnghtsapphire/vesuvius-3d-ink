"""Compact 3D Sheet-Aware Residual U-Net for segment-free 3D ink detection."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class Ink3DSheetUNet(nn.Module):
    """3-stage 3D Residual U-Net operating on 5-channel in-crop CT+sheet features.

    Designed for <= 2.5 mm crops (e.g. 128^3 or 256^3 at 8-9.6 um/voxel).
    GroupNorm ensures identical behavior across any batch size at inference.
    """
    def __init__(self, in_channels: int = 5, base_channels: int = 16):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6
        self.enc1 = ResBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ResBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ResBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(2)
        self.bottleneck = ResBlock3D(c3, c4)

        self.dec3 = ResBlock3D(c4 + c3, c3)
        self.dec2 = ResBlock3D(c3 + c2, c2)
        self.dec1 = ResBlock3D(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = F.interpolate(b, size=e3.shape[2:], mode="trilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def sparse_sheet_focal_dice_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    verso_weight: float = 1.5,
    pos_weight: float = 1.5,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Loss over sparse 3D scribble/grown labels:
      mask == 0: unlabeled (ignored)
      mask == 1: ink (positive)
      mask == 2: no_ink / air (negative)
      mask == 3: verso / verso_fibre (sheet-bleed negative, upweighted)
    """
    valid = mask > 0
    if not valid.any():
        return logits.sum() * 0.0

    lg = logits.squeeze(1)[valid]
    m = mask[valid]
    target = (m == 1).float()

    # Sample weights: boost positives slightly and penalize verso bleed
    w = torch.ones_like(target)
    w = torch.where(m == 1, torch.full_like(w, pos_weight), w)
    w = torch.where(m == 3, torch.full_like(w, verso_weight), w)

    bce = F.binary_cross_entropy_with_logits(lg, target, reduction="none")
    prob = torch.sigmoid(lg)
    pt = torch.where(target > 0.5, prob, 1.0 - prob)
    focal = ((1.0 - pt) ** gamma) * bce
    focal_loss = (focal * w).sum() / (w.sum() + 1e-6)

    # Soft Dice over labeled voxels
    inter = (prob * target).sum()
    denom = prob.sum() + target.sum() + 1.0
    dice_loss = 1.0 - (2.0 * inter + 1.0) / denom

    return 0.7 * focal_loss + 0.3 * dice_loss
