# Vesuvius 3D Ink Detection — Ink3D-SheetNet

Segment-free volumetric 3D ink detection for Herculaneum papyrus micro-CT volumes, prepared for the **Vesuvius Challenge 3D Ink Detection Prize** (deadline January 10, 2027, 11:59 PM PT).

- **Author:** Audrey Evans (`midnghtsapphire`)
- **License:** MIT (code and model weights); underlying Vesuvius Challenge CT scans are CC BY-NC 4.0 and `stos` scribble labels are MIT.

---

## 1. Method Overview

`Ink3D-SheetNet` predicts 3D ink probabilities directly inside raw cubic micro-CT crops without requiring any surface segmentation, mesh, or per-scroll tuning:

1. **Per-Crop Robust Percentile Normalization (`src/ink3d/features.py`)**: Each inference crop (<= 2.5 mm per side) is normalized strictly using non-zero voxels inside that crop alone (2nd–98th percentile clipping + z-score). No per-scroll parameters or global volume statistics are used.
2. **In-Crop 3D Local Sheet-Geometry Features**: From the single crop alone (allowed as intermediate quantities under the prize rules), we compute a 5-channel volumetric representation:
   - Channel 0: Normalized CT intensity `I`
   - Channel 1: Fine local peak contrast `I - G_1.2(I)` (~11 um at 9.6 um/voxel)
   - Channel 2: Papyrus sheet band-pass `G_1.2(I) - G_3.5(I)` (separates sheet density from inter-sheet air gaps)
   - Channel 3: 3D surface boundary gradient magnitude `|grad G_1.2(I)|`
   - Channel 4: 3D local sheet-ridge curvature `G_0.8(I) - G_2.2(I)`
3. **3D Sheet-Aware Residual U-Net (`src/ink3d/model.py`)**: A 3-stage 3D Residual U-Net (`Ink3DSheetUNet`, 1,180,625 parameters) with GroupNorm (batch-size invariant at inference) and SiLU activations, trained with a **Sparse Sheet-Localized Focal + Soft Dice Loss** that explicitly upweights `verso` / `verso_fibre` negatives (weight 1.6x) to suppress cross-sheet ink bleed.
4. **Whole-Volume / z-ROI Inference (`scripts/infer_volume.py`)**: Streams directly from local OME-Zarr directories or public HTTPS S3 OME-Zarr URLs, enforces `crop_size * voxel_size_um <= 2500 um` (2.5 mm), applies identical weights across all scrolls, and blends overlapping tiles using a 3D raised-cosine (Hann) window (Exception 2). An optional `--umbilicus` flag is exposed for Exception 1.

- **Preferred recto slab thickness for evaluation rendering:** **5 voxels** (+/- 2 voxels around the recto, ~+/- 18 um at 9 um/voxel).

---

## 2. Prize Rule Compliance & Training Data Manifest

Every training chunk is strictly outside all 13 **2027 Grand Prize** scrolls (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) and therefore has **zero overlap** with any reserved highest-z third evaluation region.

- **Label dataset:** `stos_ink_labels.parquet` from `https://huggingface.co/buckets/scrollprize/datasets/tree/stos` (MIT License).
- **CT volumes:** Level-2 (~9.6 um/voxel, scale 4x from ~2.4 um) chunks from `s3://vesuvius-challenge-open-data/`:
  - `PHerc1667` (`20251217075048-2.399um-0.2m-78keV-masked.zarr`): 20 chunks, 96,543 ink voxels, 300,153 negative voxels (259,655 verso/verso_fibre)
  - `PHerc0139` (`20260102150214-2.399um-0.2m-78keV-masked.zarr`): 16 chunks, 36,153 ink voxels, 42,206 negative voxels
  - `PHercParis4` (`20260411134726-2.400um-0.2m-78keV-masked.zarr`): 12 chunks, 13,935 ink voxels, 17,158 negative voxels
  - `PHerc0814` (`20260309142202-2.399um-0.2m-78keV-masked.zarr`): 8 chunks, 5,939 ink voxels, 12,935 negative voxels
- **Exact coordinates:** Every training chunk's S3 volume URL, level-2 `[z, y, x]` bounding box, and level-0 `[z, y, x]` bounding box is logged in `data/training_data_manifest.json`.

---

## 3. Real Benchmark Results (Public ~9.6 um Data)

All experiments used deterministic `seed=42` on real 128^3 (~1.229 mm) level-2 chunks.
- **Training set (CV benchmark):** 28 chunks from `PHerc1667` (16) + `PHerc0139` (12).
- **Spatial holdout (same scrolls, disjoint chunks):** 8 chunks from `PHerc1667` (4) + `PHerc0139` (4) — 32,196 ink + 79,665 negative voxels (including 56,497 verso voxels).
- **Strict zero-shot unseen scrolls:** 20 chunks from `PHercParis4` (12) + `PHerc0814` (8) — 19,874 ink + 30,093 negative voxels.

| Model | Spatial Val ROC-AUC | Spatial Val PR-AUC | Spatial Val Best F1 | Verso FPR @ 0.5 | Unseen Scrolls ROC-AUC | Unseen Scrolls PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1: In-Crop Normalized CT Intensity | 0.5454 | 0.3473 | 0.4470 | 0.8282 | 0.4892 | 0.3860 |
| Baseline 2: 3D Sheet-Feature GBDT | **0.6262** | **0.4022** | 0.4679 | **0.0592** | **0.5385** | **0.4203** |
| **Ink3D-SheetNet** (3D ResUNet, 60 CPU steps) | 0.6155 | 0.3809 | **0.4693** | 0.3577 | 0.4055 | 0.3353 |

Full per-scroll metrics are stored verbatim in `results/benchmark_metrics.json`.

### Honest Assessment of Compute Limits
- Training was executed strictly on free CPU compute (8 vCPUs, 15 GiB RAM, no GPU), limiting the 3D U-Net benchmark to 60 optimizer steps (240 64^3 patches) and the final 4-scroll checkpoint (`weights/ink3d_sheetnet_9um.pt`, 4.6 MB) to 90 steps (~25 wall minutes on CPU).
- On same-scroll spatial holdout, `Ink3D-SheetNet` cuts verso false-positive bleed by >2x relative to raw CT (0.3577 vs 0.8282) and raises `PHerc0139` ROC-AUC from 0.4705 to 0.6021 (PR-AUC 0.5747). However, with only 60 CPU steps on 2 scrolls, the 1.18M-parameter 3D CNN underfits/overfits cross-scroll domain shift on unseen `PHercParis4`/`PHerc0814` (0.4055 AUC), whereas the 5-feature Sheet-GBDT generalizes positively (0.5385 AUC).
- Reaching the prize's full legibility bar (>= 10 consecutive letters across >= 5 reserved Grand Prize scrolls) requires GPU-scale training (thousands of chunks across all non-reserved scrolls, 50k+ steps, and/or distilling from allowed 2.5D teachers or DINOVOL checkpoints). The training and inference scripts in this repository are GPU-ready (`--device auto`) with zero code changes required.

---

## 4. Quick Start & Running Inference

### Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run whole-volume or z-ROI inference (local OME-Zarr or S3 URL)
```bash
python scripts/infer_volume.py \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr \
  --level 0 \
  --weights weights/ink3d_sheetnet_9um.pt \
  --output ./pherc0125_ink_pred.zarr \
  --voxel-size-um 9.362 \
  --crop-size 128 \
  --stride 96 \
  --z-min 10240 --z-max 10368 \
  --device auto
```

Omit `--z-min` / `--z-max` to run on an entire volume. Outputs are stored as a Zarr v2 `uint8` probability volume (`0..255`).

### Verified Smoke Test (PHerc0125, S3 Streaming on CPU)
Running the command above on `PHerc0125` ROI `z=[10240,10368), y=[4096,4320), x=[4096,4320)` (4 overlapping 128^3 tiles = 1.198 mm <= 2.5 mm) completed in **17.38 s** on CPU (`mean_pred_prob=0.5489`, `max_pred_prob=0.6988`).

### Reproduce dataset build & training
```bash
python scripts/build_dataset.py
python scripts/train_and_eval.py --cv-steps 60 --final-steps 90 --seed 42
```
