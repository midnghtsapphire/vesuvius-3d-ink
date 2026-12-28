"""Reproducible training and cross-scroll evaluation for Ink3D-SheetNet.

Trains strictly on non-Grand-Prize public scrolls (PHerc1667, PHerc0139,
PHercParis4, PHerc0814) at level-2 (~9.6 um/voxel), with zero overlap with
any of the 13 Grand Prize reserved regions.
"""
from __future__ import annotations
import os, sys, json, time, random, argparse, gc
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ink3d.features import compute_sheet_features
from ink3d.model import Ink3DSheetUNet, sparse_sheet_focal_dice_loss

GRAND_PRIZE_SCROLLS = {
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268",
    "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
    "PHerc1218", "PHerc1447", "PHerc1545",
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, is_verso: np.ndarray | None = None) -> dict:
    auroc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    best_f1, best_th = 0.0, 0.5
    for th in np.linspace(0.15, 0.85, 29):
        f1 = float(f1_score(y_true, (y_prob >= th).astype(np.int32), zero_division=0))
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    res = {
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "roc_auc": round(auroc, 4),
        "pr_auc": round(ap, 4),
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_th, 3),
        "f1_at_0_5": round(float(f1_score(y_true, (y_prob >= 0.5).astype(np.int32), zero_division=0)), 4),
    }
    if is_verso is not None and is_verso.any():
        res["verso_fpr_at_best_th"] = round(float((y_prob[is_verso] >= best_th).mean()), 4)
        res["verso_fpr_at_0_5"] = round(float((y_prob[is_verso] >= 0.5).mean()), 4)
        res["n_verso"] = int(is_verso.sum())
    return res


def sample_patch(feat_path: str, mask: np.ndarray, pos_coords: np.ndarray, neg_coords: np.ndarray, patch_size: int = 64, rng=None):
    feats = np.load(feat_path, mmap_mode="r")
    _, D, H, W = feats.shape
    if len(pos_coords) > 0 and (rng.random() < 0.7 or len(neg_coords) == 0):
        c = pos_coords[rng.integers(0, len(pos_coords))]
    else:
        c = neg_coords[rng.integers(0, len(neg_coords))]
    c = c + rng.integers(-16, 17, size=3)
    half = patch_size // 2
    z0 = int(np.clip(c[0] - half, 0, D - patch_size))
    y0 = int(np.clip(c[1] - half, 0, H - patch_size))
    x0 = int(np.clip(c[2] - half, 0, W - patch_size))

    pf = np.array(feats[:, z0:z0+patch_size, y0:y0+patch_size, x0:x0+patch_size], dtype=np.float32)
    pm = mask[z0:z0+patch_size, y0:y0+patch_size, x0:x0+patch_size].copy()

    for axis in (1, 2, 3):
        if rng.random() < 0.5:
            pf = np.flip(pf, axis=axis)
            pm = np.flip(pm, axis=axis - 1)
    if rng.random() < 0.5:
        pf = np.swapaxes(pf, 2, 3)
        pm = np.swapaxes(pm, 1, 2)
    if rng.random() < 0.5:
        pf = pf.copy()
        pf[0] = np.clip(pf[0] * rng.uniform(0.9, 1.1) + rng.uniform(-0.15, 0.15), -3.5, 3.5)

    return np.ascontiguousarray(pf), np.ascontiguousarray(pm)


def predict_chunk_3d(model: torch.nn.Module, feat_path: str, device: torch.device) -> np.ndarray:
    """Full 128^3 single-crop inference (strictly <= 2.5 mm)."""
    model.eval()
    feats = np.array(np.load(feat_path, mmap_mode="r"), dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(feats[None]).to(device)
        logits = model(x)
        prob = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
    return prob


def train_unet(
    train_items: list[dict],
    feat_paths: dict,
    masks_cache: dict,
    coords_cache: dict,
    steps: int = 90,
    batch_size: int = 4,
    patch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    tag: str = "cv",
) -> tuple[Ink3DSheetUNet, list[float]]:
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = Ink3DSheetUNet(in_channels=5, base_channels=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    scroll_counts = {}
    for it in train_items:
        scroll_counts[it["scroll"]] = scroll_counts.get(it["scroll"], 0) + 1
    weights = np.array([1.0 / scroll_counts[it["scroll"]] for it in train_items], dtype=np.float64)
    weights /= weights.sum()

    losses = []
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        idxs = rng.choice(len(train_items), size=batch_size, p=weights)
        bf, bm = [], []
        for idx in idxs:
            fn = train_items[idx]["file"]
            pos_c, neg_c = coords_cache[fn]
            pf, pm = sample_patch(feat_paths[fn], masks_cache[fn], pos_c, neg_c, patch_size=patch_size, rng=rng)
            bf.append(pf)
            bm.append(pm)
        x = torch.from_numpy(np.stack(bf)).to(device)
        m = torch.from_numpy(np.stack(bm)).to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = sparse_sheet_focal_dice_loss(logits, m, verso_weight=1.6, pos_weight=1.4, gamma=1.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 30 == 0 or step == 1 or step == steps:
            avg_l = float(np.mean(losses[-min(20, len(losses)):]))
            print(f"[{tag}] step {step:3d}/{steps} | loss={avg_l:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)
    return model, losses


def eval_split(items: list[dict], feat_paths: dict, masks_cache: dict, pred_valid_fn) -> dict:
    all_y, all_p, all_v = [], [], []
    per_scroll = {}
    for it in items:
        fn = it["file"]
        sc = it["scroll"]
        msk = masks_cache[fn]
        valid = msk > 0
        p = pred_valid_fn(feat_paths[fn], valid).astype(np.float32)
        y = (msk[valid] == 1).astype(np.int32)
        v = (msk[valid] == 3)
        all_y.append(y)
        all_p.append(p)
        all_v.append(v)
        per_scroll.setdefault(sc, ([], [], []))
        per_scroll[sc][0].append(y)
        per_scroll[sc][1].append(p)
        per_scroll[sc][2].append(v)
    out = {
        "overall": compute_metrics(np.concatenate(all_y), np.concatenate(all_p), np.concatenate(all_v)),
        "per_scroll": {},
    }
    for sc, (ys, ps, vs) in sorted(per_scroll.items()):
        out["per_scroll"][sc] = compute_metrics(np.concatenate(ys), np.concatenate(ps), np.concatenate(vs))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="/tmp/vesuvius_work/dataset")
    parser.add_argument("--feat-dir", default="/tmp/vesuvius_work/feats")
    parser.add_argument("--repo-dir", default="/tmp/vesuvius_work/repo")
    parser.add_argument("--cv-steps", type=int, default=90)
    parser.add_argument("--final-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.feat_dir, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CPU threads: {torch.get_num_threads()}", flush=True)

    with open(os.path.join(args.dataset_dir, "chunks_index.json")) as f:
        records = json.load(f)

    for r in records:
        assert r["scroll"] not in GRAND_PRIZE_SCROLLS, f"FORBIDDEN Grand Prize scroll: {r['scroll']}"

    # Precompute 5-channel float16 features to disk (keeps RAM < 300 MB!)
    t0 = time.time()
    feat_paths, masks_cache, coords_cache = {}, {}, {}
    for idx, r in enumerate(records):
        fn = r["file"]
        fp = os.path.join(args.feat_dir, fn.replace(".npz", ".npy"))
        d = np.load(os.path.join(args.dataset_dir, fn))
        msk = d["mask"].copy()
        masks_cache[fn] = msk
        coords_cache[fn] = (np.argwhere(msk == 1), np.argwhere(msk >= 2))
        if not os.path.exists(fp):
            feats = compute_sheet_features(d["vol"]).astype(np.float16)
            np.save(fp, feats)
            del feats
        feat_paths[fn] = fp
        if (idx + 1) % 20 == 0:
            gc.collect()
    gc.collect()
    print(f"Precomputed float16 3D sheet features for {len(records)} chunks to disk in {time.time()-t0:.1f}s", flush=True)

    by_sc = {}
    for r in sorted(records, key=lambda x: x["file"]):
        by_sc.setdefault(r["scroll"], []).append(r)

    train_cv = by_sc["PHerc1667"][:16] + by_sc["PHerc0139"][:12]
    val_spatial = by_sc["PHerc1667"][16:] + by_sc["PHerc0139"][12:]
    test_unseen = by_sc["PHercParis4"] + by_sc["PHerc0814"]
    print(f"Split: train_cv={len(train_cv)} | val_spatial={len(val_spatial)} | test_unseen={len(test_unseen)}", flush=True)

    results = {
        "seed": args.seed,
        "device": str(device),
        "voxel_size_um": 9.6,
        "crop_size_voxels": 128,
        "crop_size_mm": round(128 * 9.6 / 1000.0, 3),
        "split_counts": {
            "train_cv_chunks": len(train_cv),
            "val_spatial_chunks": len(val_spatial),
            "test_unseen_scrolls_chunks": len(test_unseen),
            "train_scrolls": ["PHerc1667", "PHerc0139"],
            "unseen_test_scrolls": ["PHercParis4", "PHerc0814"],
        },
        "models": {},
    }

    # --- Baseline 1: In-crop Normalized CT Intensity ---
    def pred_intensity_valid(fp, valid):
        f0 = np.array(np.load(fp, mmap_mode="r")[0], dtype=np.float32)
        return 1.0 / (1.0 + np.exp(-f0[valid]))

    results["models"]["baseline_ct_intensity"] = {
        "val_spatial": eval_split(val_spatial, feat_paths, masks_cache, pred_intensity_valid),
        "test_unseen_scrolls": eval_split(test_unseen, feat_paths, masks_cache, pred_intensity_valid),
    }
    print("Baseline 1 (CT Intensity) unseen ROC-AUC:", results["models"]["baseline_ct_intensity"]["test_unseen_scrolls"]["overall"]["roc_auc"], flush=True)

    # --- Baseline 2: 3D Multi-Scale Sheet-Feature GBDT ---
    t_gb = time.time()
    rng = np.random.default_rng(args.seed)
    X_tr, y_tr, w_tr = [], [], []
    for it in train_cv:
        fn = it["file"]
        f = np.load(feat_paths[fn], mmap_mode="r")
        m = masks_cache[fn]
        valid = np.argwhere(m > 0)
        if len(valid) > 4000:
            valid = valid[rng.choice(len(valid), 4000, replace=False)]
        vals = np.array(f[:, valid[:, 0], valid[:, 1], valid[:, 2]], dtype=np.float32).T
        ml = m[valid[:, 0], valid[:, 1], valid[:, 2]]
        X_tr.append(vals)
        y_tr.append((ml == 1).astype(np.int32))
        w_tr.append(np.where(ml == 3, 1.5, 1.0))
    X_tr = np.concatenate(X_tr)
    y_tr = np.concatenate(y_tr)
    w_tr = np.concatenate(w_tr)
    gbdt = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, random_state=args.seed)
    gbdt.fit(X_tr, y_tr, sample_weight=w_tr)
    del X_tr, y_tr, w_tr
    gc.collect()
    print(f"Baseline 2 (Sheet-Feature GBDT) fit in {time.time()-t_gb:.1f}s", flush=True)

    def pred_gbdt_valid(fp, valid):
        f = np.load(feat_paths[fn] if False else fp, mmap_mode="r")
        coords = np.argwhere(valid)
        vals = np.array(f[:, coords[:, 0], coords[:, 1], coords[:, 2]], dtype=np.float32).T
        return gbdt.predict_proba(vals)[:, 1].astype(np.float32)

    results["models"]["baseline_sheet_gbdt"] = {
        "val_spatial": eval_split(val_spatial, feat_paths, masks_cache, pred_gbdt_valid),
        "test_unseen_scrolls": eval_split(test_unseen, feat_paths, masks_cache, pred_gbdt_valid),
    }
    print("Baseline 2 (Sheet-Feature GBDT) unseen ROC-AUC:", results["models"]["baseline_sheet_gbdt"]["test_unseen_scrolls"]["overall"]["roc_auc"], flush=True)

    # --- Our Model: Ink3D-SheetNet (3D Sheet-Aware Residual U-Net) ---
    cv_model, cv_losses = train_unet(
        train_cv, feat_paths, masks_cache, coords_cache,
        steps=args.cv_steps, batch_size=4, patch_size=64, lr=2.5e-3,
        seed=args.seed, device=device, tag="cv_unet"
    )

    def pred_unet_valid(model):
        def _fn(fp, valid):
            prob = predict_chunk_3d(model, fp, device)
            return prob[valid]
        return _fn

    results["models"]["ink3d_sheetnet_3dunet"] = {
        "params": int(sum(p.numel() for p in cv_model.parameters())),
        "train_steps": args.cv_steps,
        "final_loss": round(float(np.mean(cv_losses[-10:])), 4),
        "val_spatial": eval_split(val_spatial, feat_paths, masks_cache, pred_unet_valid(cv_model)),
        "test_unseen_scrolls": eval_split(test_unseen, feat_paths, masks_cache, pred_unet_valid(cv_model)),
    }
    print("Ink3D-SheetNet (3D ResUNet) unseen ROC-AUC:", results["models"]["ink3d_sheetnet_3dunet"]["test_unseen_scrolls"]["overall"]["roc_auc"], flush=True)
    del cv_model
    gc.collect()

    # --- Final Submission Checkpoint (all 56 non-Grand-Prize chunks across 4 scrolls) ---
    final_model, final_losses = train_unet(
        records, feat_paths, masks_cache, coords_cache,
        steps=args.final_steps, batch_size=4, patch_size=64, lr=2.5e-3,
        seed=args.seed, device=device, tag="final_unet"
    )
    ckpt_path = os.path.join(args.repo_dir, "weights", "ink3d_sheetnet_9um.pt")
    torch.save({
        "model_class": "Ink3DSheetUNet",
        "in_channels": 5,
        "base_channels": 16,
        "voxel_size_um_train": 9.6,
        "preferred_recto_slab_voxels": 5,
        "seed": args.seed,
        "train_steps": args.final_steps,
        "train_scrolls": sorted(list({r["scroll"] for r in records})),
        "n_train_chunks": len(records),
        "state_dict": final_model.state_dict(),
    }, ckpt_path)
    print(f"Saved final checkpoint to {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.2f} MB)", flush=True)

    manifest_out = {
        "compliance_statement": "Zero overlap with any of the 13 Vesuvius Challenge 2027 Grand Prize scrolls or their reserved highest-z third evaluation regions.",
        "grand_prize_scrolls_excluded": sorted(list(GRAND_PRIZE_SCROLLS)),
        "label_source": "https://huggingface.co/buckets/scrollprize/datasets/tree/stos (stos_ink_labels.parquet, MIT license)",
        "total_chunks": len(records),
        "total_ink_voxels_level2": int(sum(r["n_ink_voxels"] for r in records)),
        "total_neg_voxels_level2": int(sum(r["n_neg_voxels"] + r["n_verso_voxels"] for r in records)),
        "chunks": records,
    }
    with open(os.path.join(args.repo_dir, "data", "training_data_manifest.json"), "w") as f:
        json.dump(manifest_out, f, indent=2)

    with open(os.path.join(args.repo_dir, "results", "benchmark_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== SUMMARY TABLE ===")
    for name, m in results["models"].items():
        vs = m["val_spatial"]["overall"]
        tu = m["test_unseen_scrolls"]["overall"]
        print(f"{name:24s} | Spatial-Val AUC={vs['roc_auc']:.4f} AP={vs['pr_auc']:.4f} F1={vs['best_f1']:.4f} VersoFPR={vs.get('verso_fpr_at_best_th','n/a')} | Unseen-Scrolls AUC={tu['roc_auc']:.4f} AP={tu['pr_auc']:.4f} F1={tu['best_f1']:.4f}")


if __name__ == "__main__":
    main()
