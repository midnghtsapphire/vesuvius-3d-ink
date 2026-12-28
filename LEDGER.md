# Ledger

Append-only record of repository milestones, data provenance, and verification runs.

## 2026-12-28 — v0.1.0 Initial Release
- **Scope:** Created `vesuvius-3d-ink` for the Vesuvius Challenge 3D Ink Detection Prize (deadline 2027-01-10 23:59 PT).
- **Training Data Provenance:** 56 level-2 (~9.6 um) 128^3 chunks across 4 non-Grand-Prize scrolls (`PHerc1667`, `PHerc0139`, `PHercParis4`, `PHerc0814`) paired with `stos_ink_labels.parquet` (152,570 ink voxels, 372,452 negative voxels). Verified zero overlap with all 13 Grand Prize scrolls. Exact coordinates logged in `data/training_data_manifest.json`.
- **Benchmark Verification (`seed=42`, CPU):**
  - Spatial holdout (`PHerc1667` + `PHerc0139`): CT Intensity AUC 0.5454 (Verso FPR@0.5 0.8282) vs Sheet-GBDT AUC 0.6262 (Verso FPR@0.5 0.0592) vs `Ink3D-SheetNet` AUC 0.6155 (Verso FPR@0.5 0.3577, Best F1 0.4693).
  - Unseen scrolls (`PHercParis4` + `PHerc0814`): CT Intensity AUC 0.4892 vs Sheet-GBDT AUC 0.5385 vs `Ink3D-SheetNet` AUC 0.4055 (60 CPU steps).
- **Inference Verification:** Streamed `PHerc0125` `20250821151825` level 0 (9.362 um) ROI `z=[10240,10368), y=[4096,4320), x=[4096,4320)` directly from S3; 4 Hann-blended 128^3 tiles (1.198 mm <= 2.5 mm) completed in 17.38 s on CPU.
