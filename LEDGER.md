# Ledger

Append-only record of repository milestones, data provenance, and verification runs.

## 2026-12-28 — v0.1.0 Initial Release
- **Scope:** Created `vesuvius-3d-ink` for the Vesuvius Challenge 3D Ink Detection Prize (deadline 2027-01-10 23:59 PT).
- **Training Data Provenance:** 56 level-2 (~9.6 um) 128^3 chunks across 4 non-Grand-Prize scrolls (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0814`) paired with `stos_ink_labels.parquet` (152,570 ink voxels, 372,452 negative voxels). Verified zero overlap with all 13 Grand Prize scrolls. Exact coordinates logged in `data/training_data_manifest.json`.
- **Benchmark Verification (`seed=42`, CPU):**
  - Spatial holdout (`PHerc1667` + `PHerc0139`): CT Intensity AUC 0.5454 (Verso FPR@0.5 0.8282) vs Sheet-GBDT AUC 0.6262 (Verso FPR@0.5 0.0592) vs `Ink3D-SheetNet` AUC 0.6155 (Verso FPR@0.5 0.3577, Best F1 0.4693).
  - Unseen scrolls (`PHercParis4` + `PHerc0814`): CT Intensity AUC 0.4892 vs Sheet-GBDT AUC 0.5385 vs `Ink3D-SheetNet` AUC 0.4055 (60 CPU steps).
- **Inference Verification:** Streamed `PHerc0125` `20250821151825` level 0 (9.362 um) ROI `z=[10240,10368), y=[4096,4320), x=[4096,4320)` directly from S3; 4 Hann-blended 128^3 tiles (1.198 mm <= 2.5 mm) completed in 17.38 s on CPU.

## 2026-12-29 — v0.2.0 GPU Retraining Published
- **Scope:** Published the results of the Kaggle GPU retraining run (private kernel `audreyevans/vesuvius-3d-ink-gpu-train`, private dataset `audreyevans/vesuvius-3d-ink-chunks`, NVIDIA Tesla T4, PyTorch 2.11.0+cu130, 514.5 wall minutes). The kernel cloned this repository at `128418b465df8486ff5a87852cf0e0d82f5b617a`.
- **Runs:** seeds 42, 43, 44 on the original 28 CV training chunks (12,000 steps each) and seeds 42, 43, 44 on those 28 plus 152 extra chunks (16,000 steps each). Extra chunks: `PHerc1667` 90, `PHerc0139` 60, `PHerc0009B` 1, `PHerc0500P2` 1, from the same public `stos` labels and public CT volumes.
- **Results (`results/gpu/gpu_results.json`), spatial holdout / unseen scrolls ROC-AUC:**
  - GBDT baseline (re-evaluated): 0.6305 / 0.5335.
  - v0.1.0 CPU benchmark model (60 CPU steps, 28 CV chunks; from the v0.1.0 README): 0.6155 / 0.4055.
  - Released v0.1.0 checkpoint trained on all 56 chunks (reference only, saw the unseen-scroll chunks): 0.5683 / 0.4569.
  - Kernel-selected `gpu_cv_extra_seed43` + TTA (predefined rule: highest spatial-holdout ROC-AUC): 0.8086 / 0.6760.
  - Default published model `gpu_cv_extra_ensemble3` + TTA: 0.7960 / 0.7177 (unseen PR-AUC 0.6346; `PHercParis4` 0.6022, `PHerc0814` 0.8825).
- **Selection note:** The default ensemble was chosen after the unseen-scroll scores were known, because the prize rewards generalization to unseen scrolls and it had the best unseen-scroll ROC-AUC. Its 0.7177 is therefore a score on a set that informed the choice. The predefined spatial-holdout rule picked seed 43 + TTA (unseen 0.6760). Both are reported.
- **Leakage checks (re-run locally on the preserved kernel data):** no training chunk (original or extra) comes from any of the 13 Grand Prize scrolls; the 152 extra chunks have no duplicates, do not repeat any of the 56 original chunks, and include nothing from `PHercParis4` or `PHerc0814`; no training chunk volume is identical to a spatial-holdout or unseen-scroll chunk; 13 extra chunks and 1 CV training chunk are face- or corner-adjacent to a spatial-holdout chunk (no shared voxels, but spatially close); no training chunk is adjacent to an unseen-scroll chunk.
- **Not produced:** the planned final checkpoint trained on all chunks (`ink3d_sheetnet_9um_gpu.pt`) was skipped by the kernel's time budget. It is not published.
- **Local verification (CPU, shipped `scripts/infer_volume.py`):** default ensemble with TTA reproduced spatial ROC-AUC 0.7960 (reported 0.7960) and unseen ROC-AUC 0.7177 (reported 0.7177). Ensemble without TTA reproduced 0.8018 / 0.7112 (reported 0.8017 / 0.7111).
- **Files:** `weights/gpu/` (six checkpoints, about 2.4 MB each, all under GitHub's 100 MB file limit, no LFS), `scripts/gpu/`, `data/gpu_extra_training_chunks_index.json`, `results/gpu/`, README section 5, updated `scripts/infer_volume.py`. Nothing deleted; v0.1.0 files unchanged.
