# Changelog

All notable changes to this repository are documented in this file.

## [0.1.0] - 2026-12-28
### Added
- Initial release of `Ink3D-SheetNet` for the Vesuvius Challenge 3D Ink Detection Prize.
- Strictly in-crop 3D normalization and 5-channel local sheet-geometry feature extractor (`src/ink3d/features.py`).
- Compact 3D Residual U-Net (`Ink3DSheetUNet`, 1.18M params) with sparse verso-weighted Focal + Soft Dice loss (`src/ink3d/model.py`).
- Reproducible dataset builder (`scripts/build_dataset.py`) and 4-scroll training/benchmark script (`scripts/train_and_eval.py`).
- Prize-compliant whole-volume and z-ROI OME-Zarr inference script (`scripts/infer_volume.py`) with hard <= 2.5 mm crop enforcement and 3D Hann-weighted overlapping tile blending.
- Trained 4-scroll ~9.6 um checkpoint (`weights/ink3d_sheetnet_9um.pt`, 4.6 MB), real benchmark metrics (`results/benchmark_metrics.json`), and exact training coordinate manifest (`data/training_data_manifest.json`).
- Root `Library/README.md`, MIT `LICENSE`, and `LEDGER.md`.

## [0.2.0] - 2026-12-29
### Added
- GPU retraining of `Ink3D-SheetNet` on a free Kaggle NVIDIA Tesla T4 (514.5 wall minutes): six runs, seeds 42/43/44 on the original 28 CV training chunks and seeds 42/43/44 on those 28 plus 152 extra public `stos` chunks (`PHerc1667` 90, `PHerc0139` 60, `PHerc0009B` 1, `PHerc0500P2` 1).
- GPU checkpoints in `weights/gpu/`: `cv_extra_seed42.pt`, `cv_extra_seed43.pt`, `cv_extra_seed44.pt`, `cv_original28_seed42.pt`, `cv_original28_seed43.pt`, `cv_original28_seed44.pt` (about 2.4 MB each), plus the default ensemble spec `weights/gpu/ink3d_gpu_extra_ensemble3.json`.
- Training script `scripts/gpu/train_gpu.py` and kernel metadata `scripts/gpu/kernel-metadata.json`; extra-chunk coordinates `data/gpu_extra_training_chunks_index.json`; full metrics `results/gpu/gpu_results.json`; decoded kernel log `results/gpu/gpu_training_log.txt`.
- README section 5: full GPU results table, model-selection notes, leakage checks, published weights, run instructions, and reproduction steps.
### Changed
- `scripts/infer_volume.py`: `--weights` now accepts a single `.pt` checkpoint or an ensemble spec (`.json`, format `ink3d-ensemble-v1`); added `--tta` / `--no-tta` for 8-flip test-time augmentation. The default `--weights` is now `weights/gpu/ink3d_gpu_extra_ensemble3.json` (extra-data three-seed ensemble with TTA). Passing `--weights weights/ink3d_sheetnet_9um.pt` reproduces v0.1.0 behaviour. The v0.1.0 checkpoint is unchanged.
- Default model results (ROC-AUC): spatial holdout 0.7960, unseen scrolls `PHercParis4` + `PHerc0814` 0.7177, versus the v0.1.0 CPU benchmark model at 0.6155 / 0.4055 and the GBDT baseline at 0.6305 / 0.5335.
