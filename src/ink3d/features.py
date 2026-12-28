"""Strictly in-crop 3D normalization and local sheet-geometry features.

All operations use only voxels inside the single <= 2.5 mm inference crop,
with no external segmentation, mesh, or per-scroll parameters.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, sobel


def normalize_crop(vol: np.ndarray) -> np.ndarray:
    """Per-crop robust percentile normalization (2nd-98th percentile of non-zero voxels)."""
    x = vol.astype(np.float32, copy=False)
    nz = x[x > 0]
    if nz.size < 32:
        return np.zeros_like(x, dtype=np.float32)
    p2, p98 = np.percentile(nz, [2.0, 98.0])
    scale = max(float(p98 - p2), 1e-3)
    x_clip = np.clip((x - p2) / scale, 0.0, 1.0)
    nz_c = x_clip[x > 0]
    mu = float(nz_c.mean())
    sd = max(float(nz_c.std()), 1e-3)
    out = (x_clip - mu) / sd
    out[x == 0] = -2.5
    return np.clip(out, -3.5, 3.5).astype(np.float32)


def compute_sheet_features(vol_u8: np.ndarray) -> np.ndarray:
    """Compute 5-channel strictly in-crop 3D features: shape (5, D, H, W).

    Channels:
      0: Robustly normalized CT intensity I
      1: Fine local peak contrast I - G_1.2(I) (~11 um at 9.6 um/vox)
      2: Sheet band-pass G_1.2(I) - G_3.5(I) (papyrus sheet vs inter-sheet air gap)
      3: 3D surface gradient magnitude |grad G_1.2(I)|
      4: 3D local sheet-ridge curvature G_0.8(I) - G_2.2(I)
    """
    norm = normalize_crop(vol_u8)
    g08 = gaussian_filter(norm, sigma=0.8)
    g12 = gaussian_filter(norm, sigma=1.2)
    g22 = gaussian_filter(norm, sigma=2.2)
    g35 = gaussian_filter(norm, sigma=3.5)

    dog_fine = norm - g12
    dog_sheet = g12 - g35
    dog_ridge = g08 - g22

    gz = sobel(g12, axis=0)
    gy = sobel(g12, axis=1)
    gx = sobel(g12, axis=2)
    grad_mag = np.sqrt(gz * gz + gy * gy + gx * gx) * 0.125

    feats = np.stack([norm, dog_fine, dog_sheet, grad_mag, dog_ridge], axis=0)
    return feats.astype(np.float32)
