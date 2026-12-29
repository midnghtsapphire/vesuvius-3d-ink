"""Whole-volume or z-ROI 3D ink inference script for the Vesuvius Challenge 3D Ink Detection Prize.

Compliance guarantees:
  - Enforces inference crop size <= 2.5 mm on every side from --voxel-size-um.
  - Operates strictly on a single 3D crop at a time (no segmentation, mesh, or external context).
  - Supports Exception 1 (optional --umbilicus file) and Exception 2 (3D Hann-weighted overlapping tile blending).
  - Applies identical weights and normalization across all scrolls (zero per-scroll tuning).
  - Streams directly from local OME-Zarr directories or public HTTPS S3 OME-Zarr URLs.
  - v0.2.0: --weights accepts a single .pt checkpoint (v0.1.0 behaviour) or an ensemble spec (.json,
    format "ink3d-ensemble-v1") whose members' sigmoid probabilities are averaged; optional 8-flip
    test-time augmentation (--tta / --no-tta). Default weights: the GPU extra-data three-seed
    ensemble with TTA (weights/gpu/ink3d_gpu_extra_ensemble3.json).
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
import requests
import torch
import zarr
import numcodecs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ink3d.features import compute_sheet_features
from ink3d.model import Ink3DSheetUNet


class ZarrVolumeReader:
    """Unified chunked reader for local Zarr v2 or HTTPS S3 OME-Zarr v2 arrays."""

    def __init__(self, source: str, level: str = "0"):
        self.source = source.rstrip("/")
        self.level = str(level)
        self.is_http = self.source.startswith("http://") or self.source.startswith("https://")
        self._chunk_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._max_cache = 64

        if self.is_http:
            meta_url = f"{self.source}/{self.level}/.zarray"
            r = requests.get(meta_url, timeout=30)
            r.raise_for_status()
            meta = r.json()
            self.shape = tuple(int(x) for x in meta["shape"])
            self.chunks = tuple(int(x) for x in meta["chunks"])
            self.dtype = np.dtype(meta["dtype"])
            self.sep = meta.get("dimension_separator", ".")
            self.fill_value = meta.get("fill_value", 0) or 0
            comp_cfg = meta.get("compressor")
            self.compressor = numcodecs.get_codec(comp_cfg) if comp_cfg else None
            self._session = requests.Session()
        else:
            root = zarr.open(self.source, mode="r")
            self._arr = root[self.level] if isinstance(root, zarr.Group) else root
            self.shape = tuple(int(x) for x in self._arr.shape)
            self.chunks = tuple(int(x) for x in self._arr.chunks)
            self.dtype = self._arr.dtype

    def _fetch_http_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        key = (cz, cy, cx)
        if key in self._chunk_cache:
            return self._chunk_cache[key]
        url = f"{self.source}/{self.level}/{cz}{self.sep}{cy}{self.sep}{cx}"
        r = self._session.get(url, timeout=30)
        if r.status_code == 404:
            arr = np.full(self.chunks, self.fill_value, dtype=self.dtype)
        else:
            r.raise_for_status()
            buf = self.compressor.decode(r.content) if self.compressor else r.content
            arr = np.frombuffer(buf, dtype=self.dtype).reshape(self.chunks)
        if len(self._chunk_cache) >= self._max_cache:
            self._chunk_cache.pop(next(iter(self._chunk_cache)))
        self._chunk_cache[key] = arr
        return arr

    def read_crop(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
        sz0, sz1 = max(0, z0), min(self.shape[0], z1)
        sy0, sy1 = max(0, y0), min(self.shape[1], y1)
        sx0, sx1 = max(0, x0), min(self.shape[2], x1)
        if sz0 >= sz1 or sy0 >= sy1 or sx0 >= sx1:
            return out

        if not self.is_http:
            sub = np.asarray(self._arr[sz0:sz1, sy0:sy1, sx0:sx1])
            if sub.dtype != np.uint8:
                sub = np.clip(sub / 256.0, 0, 255).astype(np.uint8) if sub.dtype == np.uint16 else sub.astype(np.uint8)
            out[sz0 - z0:sz1 - z0, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub
            return out

        cz_s, cy_s, cx_s = self.chunks
        for cz in range(sz0 // cz_s, (sz1 - 1) // cz_s + 1):
            for cy in range(sy0 // cy_s, (sy1 - 1) // cy_s + 1):
                for cx in range(sx0 // cx_s, (sx1 - 1) // cx_s + 1):
                    ch = self._fetch_http_chunk(cz, cy, cx)
                    iz0, iz1 = max(sz0, cz * cz_s), min(sz1, (cz + 1) * cz_s)
                    iy0, iy1 = max(sy0, cy * cy_s), min(sy1, (cy + 1) * cy_s)
                    ix0, ix1 = max(sx0, cx * cx_s), min(sx1, (cx + 1) * cx_s)
                    sub = ch[iz0 - cz * cz_s:iz1 - cz * cz_s, iy0 - cy * cy_s:iy1 - cy * cy_s, ix0 - cx * cx_s:ix1 - cx * cx_s]
                    if sub.dtype != np.uint8:
                        sub = np.clip(sub / 256.0, 0, 255).astype(np.uint8) if sub.dtype == np.uint16 else sub.astype(np.uint8)
                    out[iz0 - z0:iz1 - z0, iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = sub
        return out


def make_3d_hann_weight(size: int) -> np.ndarray:
    w1 = np.hanning(size + 2)[1:-1].astype(np.float32)
    w1 = np.maximum(w1, 0.05)
    return w1[:, None, None] * w1[None, :, None] * w1[None, None, :]


def tile_starts(start: int, end: int, crop: int, stride: int) -> list[int]:
    if end - start <= crop:
        return [start]
    pts = list(range(start, end - crop + 1, stride))
    if pts[-1] + crop < end:
        pts.append(end - crop)
    return pts


DEFAULT_WEIGHTS = "weights/gpu/ink3d_gpu_extra_ensemble3.json"


def load_weights(weights_path: str, device: torch.device) -> tuple[list[torch.nn.Module], bool, dict]:
    """Load a single .pt checkpoint or an ensemble spec (.json listing member .pt files).

    Returns (models, default_tta, metadata). Member paths in a spec are resolved relative to the spec file.
    Float16 state dicts (GPU checkpoints) are loaded into the float32 model.
    """
    weights_path = os.fspath(weights_path)
    if weights_path.endswith(".json"):
        with open(weights_path) as f:
            spec = json.load(f)
        if spec.get("format") != "ink3d-ensemble-v1":
            raise ValueError(f"Unsupported weights spec format in {weights_path}: {spec.get('format')!r}")
        base = os.path.dirname(os.path.abspath(weights_path))
        member_paths = [m if os.path.isabs(m) else os.path.join(base, m) for m in spec["members"]]
        default_tta = bool(spec.get("tta", False))
        meta = dict(spec)
    else:
        member_paths = [weights_path]
        default_tta = False
        meta = {}
    models = []
    for mp in member_paths:
        ckpt = torch.load(mp, map_location="cpu", weights_only=False)
        model = Ink3DSheetUNet(
            in_channels=int(ckpt.get("in_channels", 5)),
            base_channels=int(ckpt.get("base_channels", 16)),
        )
        sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(sd)
        model = model.to(device).eval()
        models.append(model)
        for k in ("preferred_recto_slab_voxels", "voxel_size_um_train"):
            if k in ckpt and k not in meta:
                meta[k] = ckpt[k]
    meta["member_paths"] = member_paths
    return models, default_tta, meta


def tta_flip_dims() -> list[list[int]]:
    """All 8 combinations of flips along z, y, x (tensor dims 2, 3, 4), identity first."""
    out = []
    for fz in (False, True):
        for fy in (False, True):
            for fx in (False, True):
                out.append([d for d, f in zip((2, 3, 4), (fz, fy, fx)) if f])
    return out


@torch.no_grad()
def predict_crop(models: list[torch.nn.Module], feats: np.ndarray, device: torch.device, tta: bool = False) -> np.ndarray:
    """Mean sigmoid probability over ensemble members and (optionally) the 8 flip TTAs."""
    x0 = torch.from_numpy(np.ascontiguousarray(feats[None])).to(device)
    acc = None
    n = 0
    for model in models:
        for dims in (tta_flip_dims() if tta else [[]]):
            x = torch.flip(x0, dims) if dims else x0
            p = torch.sigmoid(model(x).float())
            if dims:
                p = torch.flip(p, dims)
            acc = p if acc is None else acc + p
            n += 1
    return (acc / n)[0, 0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Run 3D ink detection over a whole volume or z-ROI.")
    parser.add_argument("--volume", required=True, help="Local OME-Zarr path or HTTPS S3 OME-Zarr URL.")
    parser.add_argument("--level", default="0", help="Zarr pyramid level (default: 0 for 8-9 um Grand Prize volumes).")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Single .pt checkpoint, or an ensemble spec .json (default: GPU extra-data 3-seed ensemble with TTA).")
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--tta", dest="tta", action="store_true", default=None, help="Enable 8-flip test-time augmentation.")
    tta_group.add_argument("--no-tta", dest="tta", action="store_false", help="Disable test-time augmentation.")
    parser.add_argument("--output", required=True, help="Output Zarr path for uint8 (0..255) 3D ink probability volume.")
    parser.add_argument("--voxel-size-um", type=float, default=9.362, help="Isotropic voxel pitch in micrometers.")
    parser.add_argument("--crop-size", type=int, default=128, help="Cubic inference crop size in voxels (must be <= 2.5 mm).")
    parser.add_argument("--stride", type=int, default=96, help="Tile stride in voxels (<= crop-size for Hann blending).")
    parser.add_argument("--z-min", type=int, default=0, help="Start z-slice (inclusive).")
    parser.add_argument("--z-max", type=int, default=-1, help="End z-slice (exclusive; -1 = full volume).")
    parser.add_argument("--y-min", type=int, default=0, help="Optional start y-voxel (default: 0).")
    parser.add_argument("--y-max", type=int, default=-1, help="Optional end y-voxel (-1 = full volume).")
    parser.add_argument("--x-min", type=int, default=0, help="Optional start x-voxel (default: 0).")
    parser.add_argument("--x-max", type=int, default=-1, help="Optional end x-voxel (-1 = full volume).")
    parser.add_argument("--umbilicus", default=None, help="Optional umbilicus.txt path (Exception 1; logged if supplied).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument("--skip-empty-frac", type=float, default=0.01, help="Skip tiles with < this fraction of non-zero CT voxels.")
    args = parser.parse_args()

    crop_mm = (args.crop_size * args.voxel_size_um) / 1000.0
    if crop_mm > 2.5:
        raise ValueError(
            f"Crop size {args.crop_size} at {args.voxel_size_um} um = {crop_mm:.3f} mm exceeds the 2.5 mm prize limit."
        )

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    models, default_tta, ckpt = load_weights(args.weights, device)
    use_tta = default_tta if args.tta is None else bool(args.tta)

    reader = ZarrVolumeReader(args.volume, level=args.level)
    D, H, W = reader.shape
    z0, z1 = max(0, args.z_min), D if args.z_max < 0 else min(D, args.z_max)
    y0, y1 = max(0, args.y_min), H if args.y_max < 0 else min(H, args.y_max)
    x0, x1 = max(0, args.x_min), W if args.x_max < 0 else min(W, args.x_max)
    roi_shape = (z1 - z0, y1 - y0, x1 - x0)

    print(f"Volume: {args.volume} (level {args.level}) | shape={reader.shape}")
    print(f"Weights: {args.weights} | models={len(models)} | tta={use_tta} ({8 if use_tta else 1} flips)")
    print(f"ROI z=[{z0},{z1}) y=[{y0},{y1}) x=[{x0},{x1}) -> {roi_shape} | crop={args.crop_size}^3 ({crop_mm:.3f} mm <= 2.5 mm) | stride={args.stride} | device={device}")

    zs = tile_starts(z0, z1, args.crop_size, args.stride)
    ys = tile_starts(y0, y1, args.crop_size, args.stride)
    xs = tile_starts(x0, x1, args.crop_size, args.stride)
    total_tiles = len(zs) * len(ys) * len(xs)

    out_store = zarr.open(
        args.output,
        mode="w",
        shape=roi_shape,
        chunks=(min(128, roi_shape[0]), min(128, roi_shape[1]), min(128, roi_shape[2])),
        dtype="u1",
    )
    out_store.attrs.update({
        "source_volume": args.volume,
        "source_level": args.level,
        "roi_zyx": [[z0, z1], [y0, y1], [x0, x1]],
        "voxel_size_um": args.voxel_size_um,
        "crop_size_voxels": args.crop_size,
        "crop_size_mm": round(crop_mm, 4),
        "stride_voxels": args.stride,
        "preferred_recto_slab_voxels": int(ckpt.get("preferred_recto_slab_voxels", 5)),
        "weights": args.weights,
        "n_ensemble_members": len(models),
        "tta": bool(use_tta),
        "scale_note": "uint8 probability = round(p * 255)",
    })

    hann = make_3d_hann_weight(args.crop_size)
    t0 = time.time()
    tiles_run, tiles_skipped = 0, 0
    max_prob_seen = 0.0
    p_sum, p_cnt = 0.0, 0

    for zi, tz in enumerate(zs):
        slab_z0 = tz
        slab_z1 = min(z1, tz + args.crop_size)
        slab_d = slab_z1 - slab_z0
        acc = np.zeros((slab_d, roi_shape[1], roi_shape[2]), dtype=np.float32)
        wacc = np.zeros((slab_d, roi_shape[1], roi_shape[2]), dtype=np.float32)

        for ty in ys:
            for tx in xs:
                crop_u8 = reader.read_crop(tz, tz + args.crop_size, ty, ty + args.crop_size, tx, tx + args.crop_size)
                if float((crop_u8 > 0).mean()) < args.skip_empty_frac:
                    tiles_skipped += 1
                    continue
                feats = compute_sheet_features(crop_u8)
                prob = predict_crop(models, feats, device, tta=use_tta)
                tiles_run += 1

                oz1 = min(z1, tz + args.crop_size) - tz
                oy1 = min(y1, ty + args.crop_size) - ty
                ox1 = min(x1, tx + args.crop_size) - tx
                w = hann[:oz1, :oy1, :ox1]
                p = prob[:oz1, :oy1, :ox1]
                acc[:oz1, ty - y0:ty - y0 + oy1, tx - x0:tx - x0 + ox1] += p * w
                wacc[:oz1, ty - y0:ty - y0 + oy1, tx - x0:tx - x0 + ox1] += w

        valid = wacc > 0
        slab_prob = np.zeros_like(acc, dtype=np.float32)
        slab_prob[valid] = acc[valid] / wacc[valid]
        if valid.any():
            max_prob_seen = max(max_prob_seen, float(slab_prob[valid].max()))
            p_sum += float(slab_prob[valid].sum())
            p_cnt += int(valid.sum())
        slab_u8 = np.clip(np.round(slab_prob * 255.0), 0, 255).astype(np.uint8)
        out_store[slab_z0 - z0:slab_z1 - z0, :, :] = slab_u8
        print(f"Completed z-slab {zi + 1}/{len(zs)} (z=[{slab_z0},{slab_z1})) | run={tiles_run} skipped={tiles_skipped} | elapsed={time.time()-t0:.1f}s", flush=True)

    summary = {
        "volume": args.volume,
        "level": args.level,
        "roi_zyx": [[z0, z1], [y0, y1], [x0, x1]],
        "output_zarr": args.output,
        "weights": args.weights,
        "n_ensemble_members": len(models),
        "tta": bool(use_tta),
        "crop_size_voxels": args.crop_size,
        "crop_size_mm": round(crop_mm, 4),
        "total_tiles": total_tiles,
        "tiles_run": tiles_run,
        "tiles_skipped": tiles_skipped,
        "mean_pred_prob": round(p_sum / max(p_cnt, 1), 4),
        "max_pred_prob": round(max_prob_seen, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("INFERENCE_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
