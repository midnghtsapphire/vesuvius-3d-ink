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

The example above passes `--weights weights/ink3d_sheetnet_9um.pt` explicitly to reproduce the v0.1.0 smoke test. Since v0.2.0, omitting `--weights` uses the default GPU ensemble (see section 5).

Omit `--z-min` / `--z-max` to run on an entire volume. Outputs are stored as a Zarr v2 `uint8` probability volume (`0..255`).

### Verified Smoke Test (PHerc0125, S3 Streaming on CPU)
Running the command above on `PHerc0125` ROI `z=[10240,10368), y=[4096,4320), x=[4096,4320)` (4 overlapping 128^3 tiles = 1.198 mm <= 2.5 mm) completed in **17.38 s** on CPU (`mean_pred_prob=0.5489`, `max_pred_prob=0.6988`).

### Reproduce dataset build & training
```bash
python scripts/build_dataset.py
python scripts/train_and_eval.py --cv-steps 60 --final-steps 90 --seed 42
```


---

## 5. GPU Retraining (v0.2.0, December 2026)

The same `Ink3DSheetUNet` architecture and 5-channel in-crop features were retrained on a free Kaggle NVIDIA Tesla T4 GPU (514.5 wall minutes, PyTorch 2.11.0+cu130, mixed precision, EMA weights with decay 0.995). Six training runs completed: three seeds (42, 43, 44) on the original 28 CV training chunks (12,000 steps each), and three seeds (42, 43, 44) on those 28 chunks plus 152 extra chunks (16,000 steps each). The extra chunks come from the same public `stos` label set and public CT volumes: `PHerc1667` 90, `PHerc0139` 60, `PHerc0009B` 1, `PHerc0500P2` 1.

### Splits (unchanged from v0.1.0)
- **Training (CV):** 28 chunks from `PHerc1667` (16) + `PHerc0139` (12); the extra-data runs add 152 chunks (180 total).
- **Spatial holdout (same scrolls, disjoint chunks):** 8 chunks from `PHerc1667` (4) + `PHerc0139` (4).
- **Unseen scrolls:** 20 chunks from `PHercParis4` (12) + `PHerc0814` (8). Neither scroll appears in any GPU training set.

### Results (ROC-AUC / PR-AUC on labeled voxels; verbatim source `results/gpu/gpu_results.json`)

| Model | Spatial ROC-AUC | Spatial PR-AUC | Spatial best F1 | Spatial verso FPR@0.5 | Unseen ROC-AUC | Unseen PR-AUC | Unseen best F1 | PHercParis4 ROC-AUC | PHerc0814 ROC-AUC | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CT intensity baseline | 0.5454 | 0.3473 | 0.4470 | 0.8282 | 0.4892 | 0.3860 | 0.5691 | 0.4704 | 0.5158 |  |
| 3D sheet-feature GBDT (re-evaluated) | 0.6305 | 0.4006 | 0.4712 | 0.0610 | 0.5335 | 0.4153 | 0.5638 | 0.5038 | 0.5931 |  |
| v0.1.0 CPU checkpoint (all 56 chunks) | 0.5683 | 0.3403 | 0.4534 | 0.9539 | 0.4569 | 0.3823 | 0.5691 | 0.5015 | 0.3785 | reference only: trained on unseen-scroll chunks |
| v0.1.0 CPU checkpoint (all 56 chunks) + TTA | 0.6450 | 0.3960 | 0.4632 | 0.9982 | 0.4712 | 0.3623 | 0.5709 | 0.5173 | 0.4017 | reference only |
| gpu_cv_original28_seed42 | 0.7136 | 0.4345 | 0.5283 | 0.2023 | 0.5516 | 0.4176 | 0.4287 | 0.5212 | 0.5794 |  |
| gpu_cv_original28_seed42 + TTA | 0.7142 | 0.4324 | 0.5313 | 0.2035 | 0.5569 | 0.4215 | 0.4399 | 0.5268 | 0.5828 |  |
| gpu_cv_original28_seed43 | 0.6823 | 0.4496 | 0.4774 | 0.2323 | 0.4968 | 0.3924 | 0.4251 | 0.4186 | 0.6484 |  |
| gpu_cv_original28_seed43 + TTA | 0.6892 | 0.4560 | 0.5049 | 0.2419 | 0.4900 | 0.3919 | 0.4268 | 0.4093 | 0.6511 |  |
| gpu_cv_original28_seed44 | 0.7253 | 0.5752 | 0.5384 | 0.1195 | 0.5045 | 0.4267 | 0.4232 | 0.4649 | 0.6071 |  |
| gpu_cv_original28_seed44 + TTA | 0.7348 | 0.5844 | 0.5440 | 0.1186 | 0.5024 | 0.4209 | 0.4209 | 0.4635 | 0.6056 |  |
| gpu_cv_original28_ensemble3 | 0.7458 | 0.5644 | 0.5494 | 0.1361 | 0.5102 | 0.3970 | 0.4723 | 0.4702 | 0.5989 |  |
| gpu_cv_original28_ensemble3 + TTA | 0.7531 | 0.5676 | 0.5541 | 0.1420 | 0.5087 | 0.3960 | 0.4709 | 0.4654 | 0.6049 |  |
| gpu_cv_extra_seed42 | 0.7561 | 0.5060 | 0.5780 | 0.1824 | 0.6695 | 0.5827 | 0.5921 | 0.5431 | 0.8585 |  |
| gpu_cv_extra_seed42 + TTA | 0.7387 | 0.4783 | 0.5544 | 0.2072 | 0.6718 | 0.5678 | 0.5997 | 0.5482 | 0.8464 |  |
| gpu_cv_extra_seed43 | 0.8041 | 0.6743 | 0.5986 | 0.1772 | 0.6746 | 0.5708 | 0.5898 | 0.5942 | 0.8511 |  |
| gpu_cv_extra_seed43 + TTA | 0.8086 | 0.6652 | 0.6076 | 0.1719 | 0.6760 | 0.5869 | 0.5932 | 0.5922 | 0.8622 | kernel selection (spatial holdout) |
| gpu_cv_extra_seed44 | 0.7269 | 0.4648 | 0.5503 | 0.2520 | 0.6636 | 0.5391 | 0.5883 | 0.5858 | 0.8015 |  |
| gpu_cv_extra_seed44 + TTA | 0.7326 | 0.4662 | 0.5535 | 0.2568 | 0.6784 | 0.5420 | 0.6042 | 0.5920 | 0.8113 |  |
| gpu_cv_extra_ensemble3 | 0.8017 | 0.6158 | 0.5989 | 0.1735 | 0.7111 | 0.6345 | 0.6140 | 0.5980 | 0.8875 |  |
| gpu_cv_extra_ensemble3 + TTA | 0.7960 | 0.6058 | 0.5936 | 0.1785 | 0.7177 | 0.6346 | 0.6157 | 0.6022 | 0.8825 | **default published model** |
| gpu_cv_all_ensemble (6 models) | 0.7974 | 0.6052 | 0.5831 | 0.1268 | 0.6326 | 0.4932 | 0.6087 | 0.5483 | 0.7777 |  |
| gpu_cv_all_ensemble (6 models) + TTA | 0.7989 | 0.6111 | 0.5841 | 0.1325 | 0.6353 | 0.5012 | 0.6073 | 0.5478 | 0.7785 |  |

Notes:
- The v0.1.0 README reported the CPU benchmark model (60 CPU steps, trained on the 28 CV chunks) at 0.6155 spatial / 0.4055 unseen ROC-AUC. That model is distinct from the released v0.1.0 checkpoint, which was trained on all 56 chunks.
- The GBDT baseline was re-fit in the GPU run and scored 0.6305 / 0.5335, versus 0.6262 / 0.5385 in the v0.1.0 CPU run.
- TTA is the mean of the sigmoid probabilities over all 8 flip combinations (z, y, x). Ensembles average the member probabilities.

### Model selection (read this before comparing numbers)
- The training kernel had a **predefined selection rule**: pick the GPU candidate with the highest **spatial-holdout** ROC-AUC. That rule selected **`gpu_cv_extra_seed43` with TTA** (spatial 0.8086, unseen 0.6760).
- The **default published model** is instead the **extra-data three-seed ensemble with TTA** (`gpu_cv_extra_ensemble3` + TTA: spatial 0.7960, unseen **0.7177**). The prize evaluates generalization to scrolls the model never saw, and averaging independently seeded models is a standard way to reduce seed variance. This ensemble has the best unseen-scroll ROC-AUC of all GPU candidates.
- Be aware that the ensemble was chosen as the default **after** the unseen-scroll scores were known, so 0.7177 is a score on a set that informed this choice. The predefined spatial-holdout rule did not use unseen-scroll scores, and its pick (seed 43 + TTA) scored 0.6760 on unseen scrolls. Both are reported so the selection procedure is visible.
- Seed-to-seed spread on unseen scrolls is noticeable for single models (extra-data seeds: 0.6636 to 0.6746 without TTA), which is one reason to prefer the ensemble.

### Leakage checks
- No training chunk (original or extra) comes from any of the 13 Grand Prize scrolls.
- The 152 extra chunks are disjoint from the 56 original chunks, contain no duplicates, and include no chunk from `PHercParis4` or `PHerc0814`. No extra or CV-training chunk has a voxel volume identical to a spatial-holdout or unseen-scroll chunk.
- 13 extra chunks are face- or corner-adjacent (within one chunk step) to a spatial-holdout chunk of the same scroll, and one CV training chunk is adjacent to a spatial-holdout chunk. Adjacent chunks do not share voxels, but they are spatially close, so the spatial-holdout score is a weaker independence test than the unseen-scroll score. No training chunk is adjacent to an unseen-scroll chunk, because those are different scrolls.
- The planned final checkpoint trained on all chunks (including the unseen-scroll chunks) was **not produced**: the kernel ended after the six CV runs. No such file is published.

### Published GPU weights (`weights/gpu/`)
| File | Contents |
|---|---|
| `ink3d_gpu_extra_ensemble3.json` | **Default.** Ensemble spec: `cv_extra_seed42.pt` + `cv_extra_seed43.pt` + `cv_extra_seed44.pt`, TTA on |
| `cv_extra_seed42.pt`, `cv_extra_seed43.pt`, `cv_extra_seed44.pt` | Extra-data models (180 training chunks), EMA weights stored as float16 |
| `cv_original28_seed42.pt`, `cv_original28_seed43.pt`, `cv_original28_seed44.pt` | Original-data models (28 training chunks), kept for comparison |

The v0.1.0 checkpoint `weights/ink3d_sheetnet_9um.pt` is unchanged and still available.

### Running the default model
```bash
python scripts/infer_volume.py \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr \
  --level 0 \
  --output ./pherc0125_ink_pred.zarr \
  --voxel-size-um 9.362 \
  --crop-size 128 \
  --stride 96 \
  --z-min 10240 --z-max 10368 \
  --device auto
```
With no `--weights`, this uses `weights/gpu/ink3d_gpu_extra_ensemble3.json` (3 models x 8 flips = 24 forward passes per tile, so about 24x the compute of one v0.1.0 pass).

Other options:
- Kernel-selected single model with TTA: `--weights weights/gpu/cv_extra_seed43.pt --tta`
- v0.1.0 checkpoint (unchanged behaviour, no TTA): `--weights weights/ink3d_sheetnet_9um.pt`
- `--tta` / `--no-tta` override the default stored in an ensemble spec.

### Reproducing the GPU training
`scripts/gpu/train_gpu.py` is the training script that ran on Kaggle (kernel metadata in `scripts/gpu/kernel-metadata.json`). The script clones this repository's default branch, which was `128418b` when the run happened; to reproduce exactly, check out `128418b` after the clone (`git -C repo checkout 128418b`). The training code imports only `src/ink3d/`, which is unchanged since `128418b`. It builds the extra chunks from the public `stos` labels and S3 CT data, trains the six runs, and writes `gpu_results.json`. The extra-chunk coordinates are in `data/gpu_extra_training_chunks_index.json`, and the kernel log is in `results/gpu/gpu_training_log.txt`.

### Honest limitations
- These are voxel-level ROC-AUC scores on sparse `stos` labels from public ~9.6 um data. They are not a measurement of letter legibility on the reserved Grand Prize scrolls, which has not been tested here.
- On the unseen scrolls the result is uneven: `PHerc0814` reaches 0.8825 ROC-AUC with the default model, while `PHercParis4` reaches only 0.6022.
- Training used 180 chunks from 4 scrolls. That is still far below the scale described in section 3 for reaching the prize legibility bar.
