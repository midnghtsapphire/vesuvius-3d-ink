import os, json, time, gc, glob
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
import requests

PARQUET_PATH = "/tmp/vesuvius_work/data/stos_ink_labels.parquet"
MANIFEST_PATH = "/tmp/vesuvius_work/data/manifest.json"
OUT_DIR = "/tmp/vesuvius_work/dataset"
os.makedirs(OUT_DIR, exist_ok=True)
for p in glob.glob(os.path.join(OUT_DIR, "*.npz")):
    os.remove(p)

with open(MANIFEST_PATH) as f:
    manifest = {m["scroll"]: m for m in json.load(f)}

TARGET_SCROLLS = {"PHerc1667": 20, "PHerc0139": 16, "PHercParis4": 12, "PHerc0814": 8}

def extract_batch_pts(list_arr):
    # Returns (offsets_np, flat_xyz_np) properly sliced for this batch
    offsets = list_arr.offsets.to_numpy(zero_copy_only=False)
    child_fsl = list_arr.values
    # list_arr.offsets already index into child_fsl (starting at child_fsl.offset)
    # child_fsl.values is the flat float32 array of length >= (child_fsl.offset + len(child_fsl)) * 3
    fsl_off = child_fsl.offset
    flat_all = child_fsl.values.to_numpy(zero_copy_only=False)
    return offsets, fsl_off, flat_all

def slice_row(offsets, fsl_off, flat_all, idx):
    s = int(offsets[idx])
    e = int(offsets[idx + 1])
    if e <= s:
        return None
    a = (fsl_off + s) * 3
    b = (fsl_off + e) * 3
    return flat_all[a:b].reshape(-1, 3)

# Quick sanity check on batch 0
pf = pq.ParquetFile(PARQUET_PATH)
for batch in pf.iter_batches(batch_size=4, columns=["scroll", "label", "points_zyx"]):
    offs, foff, flat = extract_batch_pts(batch.column("points_zyx"))
    lens = [len(slice_row(offs, foff, flat, i)) for i in range(4)]
    print("Sanity check row lens:", lens, "first pt row0:", slice_row(offs, foff, flat, 0)[0].tolist(), "row1:", slice_row(offs, foff, flat, 1)[0].tolist(), flush=True)
    break

# Pass 1: Count level-2 points per chunk per scroll
chunk_stats = defaultdict(lambda: [0, 0, 0])  # [pos, neg, verso]
t0 = time.time()
for batch in pf.iter_batches(batch_size=64, columns=["scroll", "label", "grown", "points_zyx"]):
    scrolls = batch.column("scroll").to_pylist()
    labels = batch.column("label").to_pylist()
    growns = batch.column("grown").to_pylist()
    offs, foff, flat = extract_batch_pts(batch.column("points_zyx"))
    for i in range(len(scrolls)):
        sc = scrolls[i]
        if sc not in TARGET_SCROLLS:
            continue
        arr = slice_row(offs, foff, flat, i)
        if arr is None or len(arr) == 0:
            continue
        if growns[i] and len(arr) > 4000:
            arr = arr[::len(arr) // 4000]
        l2 = (arr * 0.25).astype(np.int32)
        ch = l2 >> 7
        keys1d = (ch[:, 0].astype(np.int64) << 20) | (ch[:, 1].astype(np.int64) << 10) | ch[:, 2].astype(np.int64)
        uk, cnts = np.unique(keys1d, return_counts=True)
        lb = labels[i]
        is_pos = (lb == "ink")
        is_verso = lb in ("verso", "verso_fibre")
        for k1, cnt in zip(uk, cnts):
            k1 = int(k1)
            key = (sc, k1 >> 20, (k1 >> 10) & 1023, k1 & 1023)
            st = chunk_stats[key]
            if is_pos:
                st[0] += int(cnt)
            else:
                st[1] += int(cnt)
                if is_verso:
                    st[2] += int(cnt)

print(f"Pass 1 done in {time.time()-t0:.1f}s -> {len(chunk_stats)} chunks", flush=True)

by_scroll = defaultdict(list)
for key, st in chunk_stats.items():
    if st[0] >= 15 and st[1] >= 15:
        score = min(st[0], st[1]) + 0.05 * (st[0] + st[1])
        by_scroll[key[0]].append((score, key, st))

selected = {}
sel_by_scroll = defaultdict(dict)
for sc, max_n in sorted(TARGET_SCROLLS.items()):
    items = by_scroll[sc]
    items.sort(key=lambda x: -x[0])
    chosen = items[:max_n]
    print(f"  {sc}: {len(items)} balanced -> selected {len(chosen)}", flush=True)
    for _, key, st in chosen:
        selected[key] = st
        _, cz, cy, cx = key
        k1 = (cz << 20) | (cy << 10) | cx
        sel_by_scroll[sc][k1] = key

# Pass 2: Rasterize exact level-2 masks
masks = {key: np.zeros((128, 128, 128), dtype=np.uint8) for key in selected}
t2 = time.time()
for batch in pf.iter_batches(batch_size=64, columns=["scroll", "label", "points_zyx"]):
    scrolls = batch.column("scroll").to_pylist()
    labels = batch.column("label").to_pylist()
    offs, foff, flat = extract_batch_pts(batch.column("points_zyx"))
    for i in range(len(scrolls)):
        sc = scrolls[i]
        sc_map = sel_by_scroll.get(sc)
        if not sc_map:
            continue
        arr = slice_row(offs, foff, flat, i)
        if arr is None or len(arr) == 0:
            continue
        if len(arr) > 80000:
            arr = arr[::len(arr) // 80000]
        l2 = (arr * 0.25).astype(np.int32)
        ch = l2 >> 7
        keys1d = (ch[:, 0].astype(np.int64) << 20) | (ch[:, 1].astype(np.int64) << 10) | ch[:, 2].astype(np.int64)
        uk = np.unique(keys1d)
        hits = [int(k1) for k1 in uk if int(k1) in sc_map]
        if not hits:
            continue
        lb = labels[i]
        code = 1 if lb == "ink" else (3 if lb in ("verso", "verso_fibre") else 2)
        for k1 in hits:
            key = sc_map[k1]
            _, cz, cy, cx = key
            m = (keys1d == k1)
            lz = l2[m, 0] - (cz << 7)
            ly = l2[m, 1] - (cy << 7)
            lx = l2[m, 2] - (cx << 7)
            ok = (lz >= 0) & (lz < 128) & (ly >= 0) & (ly < 128) & (lx >= 0) & (lx < 128)
            lz, ly, lx = lz[ok], ly[ok], lx[ok]
            if len(lz) == 0:
                continue
            msk = masks[key]
            if code == 1:
                msk[lz, ly, lx] = 1
            else:
                cur = msk[lz, ly, lx]
                msk[lz, ly, lx] = np.where(cur == 1, 1, code)
gc.collect()
print(f"Pass 2 done in {time.time()-t2:.1f}s", flush=True)

def fetch_chunk(key):
    sc, cz, cy, cx = key
    base = manifest[sc]["volume"].rstrip("/")
    url = f"{base}/2/{cz}/{cy}/{cx}"
    r = requests.get(url, timeout=30)
    if not r.ok:
        return key, None, f"HTTP {r.status_code}"
    raw = np.frombuffer(r.content, dtype=np.uint8)
    if raw.size != 128 * 128 * 128:
        return key, None, f"bad size {raw.size}"
    return key, raw.reshape((128, 128, 128)), "ok"

t1 = time.time()
records = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for key, vol, status in ex.map(fetch_chunk, list(selected.keys())):
        if vol is None:
            print("FAIL", key, status, flush=True)
            continue
        sc, cz, cy, cx = key
        msk = masks[key]
        n_pos = int((msk == 1).sum())
        n_neg = int((msk == 2).sum())
        n_ver = int((msk == 3).sum())
        if n_pos < 5 or (n_neg + n_ver) < 5:
            print(f"SKIP low vox {key}: pos={n_pos} neg={n_neg} ver={n_ver}", flush=True)
            continue
        fname = f"{sc}_z{cz}_y{cy}_x{cx}.npz"
        np.savez_compressed(os.path.join(OUT_DIR, fname), vol=vol, mask=msk)
        records.append({
            "file": fname,
            "scroll": sc,
            "volume_url": manifest[sc]["volume"],
            "zarr_level": 2,
            "voxel_size_um": 9.596 if sc != "PHercParis4" else 9.600,
            "chunk_zyx": [cz, cy, cx],
            "level2_bbox_zyx": [[cz*128, (cz+1)*128], [cy*128, (cy+1)*128], [cx*128, (cx+1)*128]],
            "level0_bbox_zyx": [[cz*512, (cz+1)*512], [cy*512, (cy+1)*512], [cx*512, (cx+1)*512]],
            "n_ink_voxels": n_pos,
            "n_neg_voxels": n_neg,
            "n_verso_voxels": n_ver,
            "vol_mean": float(vol.mean()),
            "vol_nonzero_frac": float((vol > 0).mean()),
        })

with open(os.path.join(OUT_DIR, "chunks_index.json"), "w") as f:
    json.dump(records, f, indent=2)

print(f"Downloaded & saved {len(records)} chunks in {time.time()-t1:.1f}s")
c = Counter(r["scroll"] for r in records)
for sc, cnt in sorted(c.items()):
    pos = sum(r["n_ink_voxels"] for r in records if r["scroll"] == sc)
    neg = sum(r["n_neg_voxels"] + r["n_verso_voxels"] for r in records if r["scroll"] == sc)
    ver = sum(r["n_verso_voxels"] for r in records if r["scroll"] == sc)
    print(f"  {sc}: {cnt} chunks | ink_vox={pos:,} | neg_vox={neg:,} (verso={ver:,})")
