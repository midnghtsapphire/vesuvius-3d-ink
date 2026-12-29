# Vesuvius 3D Ink Detection - GPU retraining of Ink3D-SheetNet
import os, sys, json, time, glob, random, gc, subprocess, shutil
T_START = time.time()
WORK = "/kaggle/working"
OUT = os.path.join(WORK, "outputs")
os.makedirs(OUT, exist_ok=True)

def log(*a):
    print(f"[{(time.time()-T_START)/60:7.2f} min]", *a, flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "pyarrow", "zarr<3", "numcodecs"], check=False)
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier

REPO = os.path.join(WORK, "repo")
subprocess.run(["git", "clone", "-q", "https://github.com/midnghtsapphire/vesuvius-3d-ink", REPO], check=True)
REPO_SHA = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
log("repo sha", REPO_SHA)
sys.path.insert(0, os.path.join(REPO, "src"))
from ink3d.features import compute_sheet_features
from ink3d.model import Ink3DSheetUNet, sparse_sheet_focal_dice_loss

GRAND_PRIZE = {"PHerc0125","PHerc0191","PHerc0211","PHerc0257","PHerc0268","PHerc0358","PHerc0800",
               "PHerc0813","PHerc0826","PHerc1203","PHerc1218","PHerc1447","PHerc1545"}

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
log("device", dev, gpu_name, "torch", torch.__version__, "cap", torch.cuda.get_device_capability(0) if dev.type=="cuda" else None)

# ---------------- locate data ----------------
inp = glob.glob("/kaggle/input/**/chunks_index.json", recursive=True)
assert inp, "dataset not attached: " + str(glob.glob("/kaggle/input/*"))
DS = os.path.dirname(inp[0])
PQ = glob.glob("/kaggle/input/**/stos_ink_labels.parquet", recursive=True)[0]
MAN = json.load(open(glob.glob("/kaggle/input/**/manifest.json", recursive=True)[0]))
MAN = {m["scroll"]: m for m in MAN}
log("dataset dir", DS, "files", len(os.listdir(DS)))

DATA = os.path.join(WORK, "dataset")
os.makedirs(DATA, exist_ok=True)
for f in glob.glob(os.path.join(DS, "*.npz")):
    shutil.copy(f, DATA)
shutil.copy(os.path.join(DS, "chunks_index.json"), DATA)
orig_records = json.load(open(os.path.join(DATA, "chunks_index.json")))
orig_files = {r["file"] for r in orig_records}

# ---------------- extra chunks (more data from the same public label set) ----------------
import requests
import pyarrow.parquet as pq
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

def slice_row(offsets, fsl_off, flat_all, idx):
    s = int(offsets[idx]); e = int(offsets[idx + 1])
    if e <= s: return None
    a = (fsl_off + s) * 3; b = (fsl_off + e) * 3
    return flat_all[a:b].reshape(-1, 3)

def parts(col):
    offsets = col.offsets.to_numpy(zero_copy_only=False)
    child = col.values
    return offsets, child.offset, child.values.to_numpy(zero_copy_only=False)

EXTRA_TARGETS = {"PHerc1667": 90, "PHerc0139": 60, "PHerc0009B": 12, "PHerc0500P2": 8}
extra_records = []
try:
    t0 = time.time()
    pf = pq.ParquetFile(PQ)
    chunk_stats = defaultdict(lambda: [0, 0, 0])
    for batch in pf.iter_batches(batch_size=64, columns=["scroll", "label", "grown", "points_zyx"]):
        scrolls = batch.column("scroll").to_pylist(); labels = batch.column("label").to_pylist(); growns = batch.column("grown").to_pylist()
        offs, foff, flat = parts(batch.column("points_zyx"))
        for i in range(len(scrolls)):
            sc = scrolls[i]
            if sc not in EXTRA_TARGETS: continue
            arr = slice_row(offs, foff, flat, i)
            if arr is None or len(arr) == 0: continue
            if growns[i] and len(arr) > 4000: arr = arr[::len(arr)//4000]
            ch = (arr * 0.25).astype(np.int32) >> 7
            keys1d = (ch[:,0].astype(np.int64) << 20) | (ch[:,1].astype(np.int64) << 10) | ch[:,2].astype(np.int64)
            uk, cnts = np.unique(keys1d, return_counts=True)
            lb = labels[i]; is_pos = lb == "ink"; is_verso = lb in ("verso", "verso_fibre")
            for k1, cnt in zip(uk, cnts):
                key = (sc, int(k1) >> 20, (int(k1) >> 10) & 1023, int(k1) & 1023)
                st = chunk_stats[key]
                if is_pos: st[0] += int(cnt)
                else:
                    st[1] += int(cnt)
                    if is_verso: st[2] += int(cnt)
    log("extra pass1", len(chunk_stats), "chunks", f"{time.time()-t0:.0f}s")
    orig_keys = {(r["scroll"], *r["chunk_zyx"]) for r in orig_records}
    by_scroll = defaultdict(list)
    for key, st in chunk_stats.items():
        if key in orig_keys: continue
        if st[0] >= 15 and st[1] >= 15:
            score = min(st[0], st[1]) + 0.05 * (st[0] + st[1])
            by_scroll[key[0]].append((score, key, st))
    selected = {}
    sel_by_scroll = defaultdict(dict)
    for sc, max_n in sorted(EXTRA_TARGETS.items()):
        items = sorted(by_scroll[sc], key=lambda x: -x[0])[:max_n]
        log(" extra", sc, "candidates", len(by_scroll[sc]), "selected", len(items))
        for _, key, st in items:
            selected[key] = st
            _, cz, cy, cx = key
            sel_by_scroll[sc][(cz << 20) | (cy << 10) | cx] = key
    masks = {key: np.zeros((128,128,128), dtype=np.uint8) for key in selected}
    for batch in pf.iter_batches(batch_size=64, columns=["scroll", "label", "points_zyx"]):
        scrolls = batch.column("scroll").to_pylist(); labels = batch.column("label").to_pylist()
        offs, foff, flat = parts(batch.column("points_zyx"))
        for i in range(len(scrolls)):
            sc = scrolls[i]; sc_map = sel_by_scroll.get(sc)
            if not sc_map: continue
            arr = slice_row(offs, foff, flat, i)
            if arr is None or len(arr) == 0: continue
            if len(arr) > 80000: arr = arr[::len(arr)//80000]
            l2 = (arr * 0.25).astype(np.int32)
            ch = l2 >> 7
            keys1d = (ch[:,0].astype(np.int64) << 20) | (ch[:,1].astype(np.int64) << 10) | ch[:,2].astype(np.int64)
            hits = [int(k1) for k1 in np.unique(keys1d) if int(k1) in sc_map]
            if not hits: continue
            lb = labels[i]
            code = 1 if lb == "ink" else (3 if lb in ("verso", "verso_fibre") else 2)
            for k1 in hits:
                key = sc_map[k1]; _, cz, cy, cx = key
                m = keys1d == k1
                lz = l2[m,0] - (cz << 7); ly = l2[m,1] - (cy << 7); lx = l2[m,2] - (cx << 7)
                ok = (lz>=0)&(lz<128)&(ly>=0)&(ly<128)&(lx>=0)&(lx<128)
                lz, ly, lx = lz[ok], ly[ok], lx[ok]
                if len(lz) == 0: continue
                msk = masks[key]
                if code == 1: msk[lz, ly, lx] = 1
                else:
                    cur = msk[lz, ly, lx]
                    msk[lz, ly, lx] = np.where(cur == 1, 1, code)
    def fetch(key):
        sc, cz, cy, cx = key
        base = MAN[sc]["volume"].rstrip("/")
        for attempt in range(4):
            try:
                r = requests.get(f"{base}/2/{cz}/{cy}/{cx}", timeout=60)
                if r.ok:
                    raw = np.frombuffer(r.content, dtype=np.uint8)
                    if raw.size == 128**3: return key, raw.reshape(128,128,128), "ok"
                    # compressed chunk? try zarr
                    try:
                        import zarr
                        z = zarr.open(base + "/2", mode="r")
                        v = np.asarray(z[cz*128:(cz+1)*128, cy*128:(cy+1)*128, cx*128:(cx+1)*128])
                        if v.shape == (128,128,128): return key, v.astype(np.uint8), "ok-zarr"
                    except Exception as e:
                        return key, None, f"bad size {raw.size} {e}"
                st = f"HTTP {r.status_code}"
            except Exception as e:
                st = str(e)
            time.sleep(2)
        return key, None, st
    with ThreadPoolExecutor(max_workers=12) as ex:
        for key, vol, status in ex.map(fetch, list(selected.keys())):
            if vol is None:
                log("FAIL", key, status); continue
            msk = masks[key]
            n_pos = int((msk==1).sum()); n_neg = int((msk==2).sum()); n_ver = int((msk==3).sum())
            if n_pos < 5 or (n_neg + n_ver) < 5: continue
            sc, cz, cy, cx = key
            fname = f"{sc}_z{cz}_y{cy}_x{cx}.npz"
            np.savez_compressed(os.path.join(DATA, fname), vol=vol, mask=msk)
            extra_records.append({"file": fname, "scroll": sc, "volume_url": MAN[sc]["volume"], "zarr_level": 2,
                "chunk_zyx": [cz, cy, cx],
                "level2_bbox_zyx": [[cz*128,(cz+1)*128],[cy*128,(cy+1)*128],[cx*128,(cx+1)*128]],
                "level0_bbox_zyx": [[cz*512,(cz+1)*512],[cy*512,(cy+1)*512],[cx*512,(cx+1)*512]],
                "n_ink_voxels": n_pos, "n_neg_voxels": n_neg, "n_verso_voxels": n_ver,
                "vol_mean": float(vol.mean()), "vol_nonzero_frac": float((vol>0).mean())})
    log("extra chunks saved", len(extra_records), dict(Counter(r["scroll"] for r in extra_records)), f"{time.time()-t0:.0f}s")
except Exception as e:
    import traceback; traceback.print_exc()
    log("extra chunk build failed:", e)
json.dump(extra_records, open(os.path.join(OUT, "extra_chunks_index.json"), "w"), indent=1)

records = orig_records + extra_records
for r in records:
    assert r["scroll"] not in GRAND_PRIZE, r["scroll"]

# ---------------- features ----------------
FEAT = os.path.join(WORK, "feats"); os.makedirs(FEAT, exist_ok=True)
feat_paths, masks_cache, coords_cache = {}, {}, {}
t0 = time.time()
def mkfeat(r):
    fn = r["file"]
    d = np.load(os.path.join(DATA, fn))
    fp = os.path.join(FEAT, fn.replace(".npz", ".npy"))
    feats = compute_sheet_features(d["vol"]).astype(np.float16)
    np.save(fp, feats)
    return fn, fp, d["mask"].copy()
with ThreadPoolExecutor(max_workers=4) as ex:
    for fn, fp, msk in ex.map(mkfeat, records):
        feat_paths[fn] = fp; masks_cache[fn] = msk
        coords_cache[fn] = (np.argwhere(msk == 1), np.argwhere(msk >= 2))
log("features", len(records), f"{time.time()-t0:.0f}s")

by_sc = {}
for r in sorted(orig_records, key=lambda x: x["file"]):
    by_sc.setdefault(r["scroll"], []).append(r)
train_cv = by_sc["PHerc1667"][:16] + by_sc["PHerc0139"][:12]
val_spatial = by_sc["PHerc1667"][16:] + by_sc["PHerc0139"][12:]
test_unseen = by_sc["PHercParis4"] + by_sc["PHerc0814"]
extra_train = [r for r in extra_records if r["scroll"] in ("PHerc1667", "PHerc0139", "PHerc0009B", "PHerc0500P2")]
log("split", len(train_cv), len(val_spatial), len(test_unseen), "extra_train", len(extra_train))

def compute_metrics(y_true, y_prob, is_verso=None):
    auroc = float(roc_auc_score(y_true, y_prob)); ap = float(average_precision_score(y_true, y_prob))
    best_f1, best_th = 0.0, 0.5
    for th in np.linspace(0.15, 0.85, 29):
        f1 = float(f1_score(y_true, (y_prob >= th).astype(np.int32), zero_division=0))
        if f1 > best_f1: best_f1, best_th = f1, float(th)
    res = {"n_pos": int((y_true==1).sum()), "n_neg": int((y_true==0).sum()), "roc_auc": round(auroc,4), "pr_auc": round(ap,4),
           "best_f1": round(best_f1,4), "best_f1_threshold": round(best_th,3),
           "f1_at_0_5": round(float(f1_score(y_true, (y_prob>=0.5).astype(np.int32), zero_division=0)),4)}
    if is_verso is not None and is_verso.any():
        res["verso_fpr_at_best_th"] = round(float((y_prob[is_verso] >= best_th).mean()),4)
        res["verso_fpr_at_0_5"] = round(float((y_prob[is_verso] >= 0.5).mean()),4)
        res["n_verso"] = int(is_verso.sum())
    return res

EVAL_CACHE = {}
def eval_items(items):
    key = tuple(it["file"] for it in items)
    if key not in EVAL_CACHE:
        ys, vs, scs = [], [], []
        for it in items:
            m = masks_cache[it["file"]]; valid = m > 0
            ys.append((m[valid]==1).astype(np.int32)); vs.append(m[valid]==3); scs.append(np.full(valid.sum(), it["scroll"]))
        EVAL_CACHE[key] = (np.concatenate(ys), np.concatenate(vs), np.concatenate(scs), [int(valid.sum()) for valid in [masks_cache[it["file"]]>0 for it in items]])
    return EVAL_CACHE[key]

def summarize(items, preds):
    y, v, scs, _ = eval_items(items)
    p = np.concatenate(preds)
    out = {"overall": compute_metrics(y, p, v), "per_scroll": {}}
    for sc in sorted(set(scs.tolist())):
        m = scs == sc
        out["per_scroll"][sc] = compute_metrics(y[m], p[m], v[m])
    return out

# ---------------- GPU feature tensors & prediction ----------------
FEAT_GPU = {}
def feat_gpu(fn):
    if fn not in FEAT_GPU:
        FEAT_GPU[fn] = torch.from_numpy(np.array(np.load(feat_paths[fn]), dtype=np.float32)).to(dev)
    return FEAT_GPU[fn]

def tta_transforms():
    ts = []
    for fx in (False, True):
        for fy in (False, True):
            for fz in (False, True):
                ts.append((fz, fy, fx, False))
    return ts

@torch.no_grad()
def predict_full(model, fn, tta=False):
    model.eval()
    x0 = feat_gpu(fn)[None]
    acc = None; n = 0
    for (fz, fy, fx, _) in (tta_transforms() if tta else [(False, False, False, False)]):
        x = x0
        dims = [d for d, f in zip((2,3,4), (fz, fy, fx)) if f]
        if dims: x = torch.flip(x, dims)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type=="cuda")):
            lg = model(x)
        p = torch.sigmoid(lg.float())
        if dims: p = torch.flip(p, dims)
        acc = p if acc is None else acc + p; n += 1
    return (acc / n)[0, 0].cpu().numpy()

def predict_items(models, items, tta=False):
    preds = []
    for it in items:
        m = masks_cache[it["file"]]; valid = m > 0
        ps = [predict_full(md, it["file"], tta)[valid] for md in models]
        preds.append(np.mean(ps, axis=0).astype(np.float32))
    return preds

# ---------------- sampling / training ----------------
def sample_patch(fn, patch, rng, strong=True):
    feats = np.load(feat_paths[fn], mmap_mode="r")
    mask = masks_cache[fn]
    pos_c, neg_c = coords_cache[fn]
    _, D, H, W = feats.shape
    if len(pos_c) > 0 and (rng.random() < 0.7 or len(neg_c) == 0):
        c = pos_c[rng.integers(0, len(pos_c))]
    else:
        c = neg_c[rng.integers(0, len(neg_c))]
    c = c + rng.integers(-16, 17, size=3)
    half = patch // 2
    z0 = int(np.clip(c[0]-half, 0, D-patch)); y0 = int(np.clip(c[1]-half, 0, H-patch)); x0 = int(np.clip(c[2]-half, 0, W-patch))
    pf = np.array(feats[:, z0:z0+patch, y0:y0+patch, x0:x0+patch], dtype=np.float32)
    pm = mask[z0:z0+patch, y0:y0+patch, x0:x0+patch].copy()
    for axis in (1, 2, 3):
        if rng.random() < 0.5:
            pf = np.flip(pf, axis=axis); pm = np.flip(pm, axis=axis-1)
    k = int(rng.integers(0, 4))
    if k:
        pf = np.rot90(pf, k, axes=(2, 3)); pm = np.rot90(pm, k, axes=(1, 2))
    if rng.random() < 0.5:
        pf = np.swapaxes(pf, 1, 2); pm = np.swapaxes(pm, 0, 1)
    if rng.random() < 0.5:
        pf = np.swapaxes(pf, 1, 3); pm = np.swapaxes(pm, 0, 2)
    pf = np.ascontiguousarray(pf)
    if rng.random() < 0.5:
        pf[0] = np.clip(pf[0] * rng.uniform(0.85, 1.15) + rng.uniform(-0.2, 0.2), -3.5, 3.5)
    if strong:
        if rng.random() < 0.5:
            g = rng.uniform(0.7, 1.4)
            pf[0] = np.clip(np.sign(pf[0]) * np.abs(pf[0]) ** g, -3.5, 3.5)
        if rng.random() < 0.5:
            pf += rng.normal(0, rng.uniform(0.02, 0.12), size=pf.shape).astype(np.float32)
        if rng.random() < 0.25:
            # coarse cutout
            s = int(rng.integers(8, 24))
            zz = int(rng.integers(0, patch-s)); yy = int(rng.integers(0, patch-s)); xx = int(rng.integers(0, patch-s))
            pf[:, zz:zz+s, yy:yy+s, xx:xx+s] = 0.0
    return pf, np.ascontiguousarray(pm)

def train(train_items, steps, seed, tag, patch=64, batch=8, lr=1.5e-3, base=16, eval_every=0,
          eval_sets=None, time_limit_s=None, strong=True, ema_decay=0.995):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model = Ink3DSheetUNet(in_channels=5, base_channels=base).to(dev)
    ema = Ink3DSheetUNet(in_channels=5, base_channels=base).to(dev)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warm = max(50, steps // 50)
    def lr_at(s):
        if s < warm: return (s + 1) / warm
        t = (s - warm) / max(1, steps - warm)
        return 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    counts = Counter(it["scroll"] for it in train_items)
    w = np.array([1.0 / counts[it["scroll"]] for it in train_items]); w /= w.sum()
    losses = []; curve = []; snaps = []
    t0 = time.time(); model.train()
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=4)
    def make_batch():
        idxs = rng.choice(len(train_items), size=batch, p=w)
        seeds = rng.integers(0, 2**31 - 1, size=batch)
        res = list(pool.map(lambda a: sample_patch(train_items[a[0]]["file"], patch, np.random.default_rng(a[1]), strong), zip(idxs, seeds)))
        return np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
    stopped_early = False
    for step in range(1, steps + 1):
        bf, bm = make_batch()
        x = torch.from_numpy(bf).to(dev, non_blocking=True)
        m = torch.from_numpy(bm).to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            logits = model(x)
        loss = sparse_sheet_focal_dice_loss(logits.float(), m, verso_weight=1.6, pos_weight=1.4, gamma=1.5)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt); scaler.update(); sched.step()
        with torch.no_grad():
            d = min(ema_decay, (1 + step) / (10 + step))
            for pe, pm_ in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm_.detach(), alpha=1 - d)
            for be, bm_ in zip(ema.buffers(), model.buffers()):
                be.copy_(bm_)
        losses.append(float(loss.item()))
        if step % 250 == 0 or step == 1:
            log(f"[{tag}] step {step}/{steps} loss={np.mean(losses[-100:]):.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s")
        if eval_every and (step % eval_every == 0 or step == steps) and eval_sets:
            row = {"step": step, "loss": round(float(np.mean(losses[-100:])), 4)}
            for name, items in eval_sets.items():
                s = summarize(items, predict_items([ema], items, tta=False))
                row[name + "_auc"] = s["overall"]["roc_auc"]; row[name + "_ap"] = s["overall"]["pr_auc"]
            curve.append(row); log(f"[{tag}] eval", row)
            model.train()
        if time_limit_s and time.time() - t0 > time_limit_s:
            log(f"[{tag}] time limit reached at step {step}"); stopped_early = True; break
    pool.shutdown()
    info = {"tag": tag, "steps_run": len(losses), "steps_planned": steps, "final_loss": round(float(np.mean(losses[-50:])), 4),
            "train_seconds": round(time.time() - t0, 1), "seed": seed, "patch": patch, "batch": batch, "lr": lr, "base": base,
            "n_train_chunks": len(train_items), "train_scrolls": sorted(counts), "curve": curve, "stopped_early": stopped_early}
    return model, ema, info

def save_sd(model, path, meta):
    sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    torch.save({**meta, "state_dict": sd}, path)
    log("saved", path, f"{os.path.getsize(path)/1e6:.2f} MB")

RESULTS = {"repo_sha": REPO_SHA, "gpu": gpu_name, "torch": torch.__version__,
           "split_counts": {"train_cv_chunks": len(train_cv), "val_spatial_chunks": len(val_spatial), "test_unseen_scrolls_chunks": len(test_unseen),
                            "extra_train_chunks": len(extra_train), "extra_by_scroll": dict(Counter(r["scroll"] for r in extra_train))},
           "models": {}, "runs": {}}
EVAL_SETS = {"spatial": val_spatial, "unseen": test_unseen}

def record(name, models, info=None, tta_opts=(False, True)):
    entry = {} if info is None else dict(info)
    entry["n_ensemble"] = len(models)
    for tta in tta_opts:
        key = "tta" if tta else "no_tta"
        entry[key] = {"val_spatial": summarize(val_spatial, predict_items(models, val_spatial, tta)),
                      "test_unseen_scrolls": summarize(test_unseen, predict_items(models, test_unseen, tta))}
        log(f"RESULT {name} [{key}] spatial AUC={entry[key]['val_spatial']['overall']['roc_auc']} unseen AUC={entry[key]['test_unseen_scrolls']['overall']['roc_auc']}")
    RESULTS["models"][name] = entry
    json.dump(RESULTS, open(os.path.join(OUT, "gpu_results.json"), "w"), indent=2)
    return entry

# baselines (recomputed for sanity)
def pred_intensity(items):
    out = []
    for it in items:
        m = masks_cache[it["file"]]; valid = m > 0
        f0 = np.array(np.load(feat_paths[it["file"]], mmap_mode="r")[0], dtype=np.float32)
        out.append(1.0 / (1.0 + np.exp(-f0[valid])))
    return out
RESULTS["models"]["baseline_ct_intensity"] = {"val_spatial": summarize(val_spatial, pred_intensity(val_spatial)),
                                              "test_unseen_scrolls": summarize(test_unseen, pred_intensity(test_unseen))}
rng = np.random.default_rng(42)
X_tr, y_tr, w_tr = [], [], []
for it in train_cv:
    fn = it["file"]; f = np.load(feat_paths[fn], mmap_mode="r"); m = masks_cache[fn]
    valid = np.argwhere(m > 0)
    if len(valid) > 4000: valid = valid[rng.choice(len(valid), 4000, replace=False)]
    X_tr.append(np.array(f[:, valid[:,0], valid[:,1], valid[:,2]], dtype=np.float32).T)
    ml = m[valid[:,0], valid[:,1], valid[:,2]]
    y_tr.append((ml == 1).astype(np.int32)); w_tr.append(np.where(ml == 3, 1.5, 1.0))
gbdt = HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, random_state=42)
gbdt.fit(np.concatenate(X_tr), np.concatenate(y_tr), sample_weight=np.concatenate(w_tr))
def pred_gbdt(items):
    out = []
    for it in items:
        m = masks_cache[it["file"]]; valid = m > 0
        f = np.load(feat_paths[it["file"]], mmap_mode="r"); coords = np.argwhere(valid)
        vals = np.array(f[:, coords[:,0], coords[:,1], coords[:,2]], dtype=np.float32).T
        out.append(gbdt.predict_proba(vals)[:, 1].astype(np.float32))
    return out
RESULTS["models"]["baseline_sheet_gbdt"] = {"val_spatial": summarize(val_spatial, pred_gbdt(val_spatial)),
                                           "test_unseen_scrolls": summarize(test_unseen, pred_gbdt(test_unseen))}
for b in ("baseline_ct_intensity", "baseline_sheet_gbdt"):
    log("BASE", b, RESULTS["models"][b]["val_spatial"]["overall"]["roc_auc"], RESULTS["models"][b]["test_unseen_scrolls"]["overall"]["roc_auc"])

# CPU checkpoint from repo
cpu_ck = torch.load(os.path.join(REPO, "weights", "ink3d_sheetnet_9um.pt"), map_location=dev, weights_only=False)
cpu_model = Ink3DSheetUNet(in_channels=5, base_channels=16).to(dev)
cpu_model.load_state_dict(cpu_ck["state_dict"])
record("cpu_v0.1.0_final_checkpoint_all4scrolls", [cpu_model], {"note": "released v0.1.0 checkpoint trained 90 CPU steps on all 56 chunks (includes the unseen-scroll chunks), shown for reference only"})

# ---- Run A: original data, long GPU training, 3 seeds ----
BUDGET_S = float(os.environ.get("BUDGET_HOURS", "7.0")) * 3600
emas_A = []
for seed in (42, 43, 44):
    _, ema, info = train(train_cv, steps=12000, seed=seed, tag=f"A_orig_s{seed}", patch=64, batch=8, lr=1.5e-3,
                         eval_every=1500, eval_sets=EVAL_SETS)
    emas_A.append(ema)
    record(f"gpu_cv_original28_seed{seed}", [ema], info)
    save_sd(ema, os.path.join(OUT, f"cv_original28_seed{seed}.pt"), {"model_class": "Ink3DSheetUNet", "in_channels": 5, "base_channels": 16, "seed": seed, "steps": info["steps_run"], "train": "cv original 28 chunks"})
record("gpu_cv_original28_ensemble3", emas_A, {"seeds": [42, 43, 44]})

# ---- Run B: original + extra chunks, 3 seeds ----
emas_B = []
if extra_train:
    train_B = train_cv + extra_train
    for seed in (42, 43, 44):
        if time.time() - T_START > BUDGET_S:
            log("budget reached before B seed", seed); break
        _, ema, info = train(train_B, steps=16000, seed=seed, tag=f"B_extra_s{seed}", patch=64, batch=8, lr=1.5e-3,
                             eval_every=2000, eval_sets=EVAL_SETS)
        emas_B.append(ema)
        record(f"gpu_cv_extra_seed{seed}", [ema], info)
        save_sd(ema, os.path.join(OUT, f"cv_extra_seed{seed}.pt"), {"model_class": "Ink3DSheetUNet", "in_channels": 5, "base_channels": 16, "seed": seed, "steps": info["steps_run"], "train": "cv original 28 + extra chunks"})
    if emas_B:
        record(f"gpu_cv_extra_ensemble{len(emas_B)}", emas_B, {"seeds": [42, 43, 44][:len(emas_B)]})
        record("gpu_cv_all_ensemble", emas_A + emas_B, {"note": "ensemble of original-data and extra-data CV models"})

# ---- selection by spatial holdout only ----
def spatial_auc(name, key):
    return RESULTS["models"][name][key]["val_spatial"]["overall"]["roc_auc"]
cands = [(n, k) for n in RESULTS["models"] if n.startswith("gpu_cv_") for k in ("no_tta", "tta")]
best = max(cands, key=lambda nk: spatial_auc(*nk))
RESULTS["selected_by_spatial_holdout"] = {"model": best[0], "inference": best[1], "spatial_auc": spatial_auc(*best),
    "unseen_auc": RESULTS["models"][best[0]][best[1]]["test_unseen_scrolls"]["overall"]["roc_auc"]}
log("SELECTED", RESULTS["selected_by_spatial_holdout"])
json.dump(RESULTS, open(os.path.join(OUT, "gpu_results.json"), "w"), indent=2)

# ---- final submission checkpoint: all non-Grand-Prize chunks, longer ----
final_items = records  # original 56 + extras
if time.time() - T_START < BUDGET_S + 3600:
    _, ema_f, info_f = train(final_items, steps=16000 if extra_train else 12000, seed=42, tag="final_all", patch=64, batch=8, lr=1.5e-3)
    save_sd(ema_f, os.path.join(OUT, "ink3d_sheetnet_9um_gpu.pt"), {"model_class": "Ink3DSheetUNet", "in_channels": 5, "base_channels": 16,
            "voxel_size_um_train": 9.6, "preferred_recto_slab_voxels": 5, "seed": 42, "train_steps": info_f["steps_run"],
            "train_scrolls": info_f["train_scrolls"], "n_train_chunks": len(final_items), "ema": True, "trained_on": "Kaggle GPU " + gpu_name})
    RESULTS["final_checkpoint"] = info_f
    # reference-only eval (final model saw all scrolls, so NOT a held-out metric)
    RESULTS["final_checkpoint_reference_eval_not_held_out"] = {
        "val_spatial": summarize(val_spatial, predict_items([ema_f], val_spatial, True)),
        "test_unseen_scrolls": summarize(test_unseen, predict_items([ema_f], test_unseen, True))}

RESULTS["wall_minutes"] = round((time.time() - T_START) / 60, 1)
json.dump(RESULTS, open(os.path.join(OUT, "gpu_results.json"), "w"), indent=2)
log("DONE wall minutes", RESULTS["wall_minutes"])
