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
