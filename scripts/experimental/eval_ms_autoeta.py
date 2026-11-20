import os
"""Unified multi-scale spectral head with source-validation auto eta selection.

For each (dataset, seed):
  - split source labels into train/val (stratified per class, 80/20)
  - train 5xMLP ensemble on 3/5/7 neighborhood-mean spectra (source train only)
  - choose eta in grid by SOURCE-VAL fused accuracy (no target GT)
  - apply chosen eta on target, report OA/AA
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, uniform_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
from data import (PatchDataset, budgeted_source_split, coordinates_from_mask,
                  load_target_ground_truth_only)  # noqa: E402
import torch.utils.data as data  # noqa: E402

DEV = ps.DEV


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_spectra(img, coords, W, size):
    H = img.shape[0]
    tmp = np.empty((H, img.shape[1], img.shape[2]), dtype=np.float32)
    for b in range(img.shape[2]):
        tmp[:, :, b] = uniform_filter(img[:, :, b], size=size, mode="nearest")
    return l2n(tmp.reshape(-1, img.shape[2])[coords[:, 0] * W + coords[:, 1]])


def src_probs(m, img, coords, ps_size):
    ld = data.DataLoader(PatchDataset(img, coords, patch_size=ps_size, labels=None, augment=False),
                         batch_size=256, shuffle=False)
    out = []
    with torch.no_grad():
        for x in ld:
            xb = x[0] if isinstance(x, (list, tuple)) else x
            out.append(torch.softmax(m(xb.to(DEV)).logits.float(), 1).cpu().numpy())
    return np.concatenate(out, 0)


def gsd_of(args):
    try:
        import yaml
        from pathlib import Path
        ds = getattr(args, "dataset", "")
        cfg = Path(__file__).resolve().parents[1] / "datasets" / str(ds) / "config.yaml"
        return float((yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("gsd_m", 0.0))
    except Exception:
        return 0.0


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--grid", default="0,0.1,0.2,0.3,0.4")
a = ap.parse_args()
GRID = [float(v) for v in a.grid.split(",")]

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0

# main probs on target
logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = F.softmax(torch.from_numpy(logits), 1).numpy()
gsd = gsd_of(t)
sig = float(max(0.0, min(3.0, round((60.0 - gsd * int(t.patch_size)) / 20.0)))) if gsd > 0 else 0.0
pm = np.zeros((H, W, C), dtype=np.float32)
pm[coords[:, 0], coords[:, 1]] = prob.astype(np.float32)
if sig > 0:
    for c in range(C):
        pm[:, :, c] = gaussian_filter(pm[:, :, c], sigma=sig, mode="nearest")
base_t = pm[coords[:, 0], coords[:, 1]].astype(np.float64)

# source split
tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=1237 + 11,
                              samples_per_class=180, train_fraction=1.0)
all_sc = coordinates_from_mask(tr > 0)
all_sl = tr[all_sc[:, 0], all_sc[:, 1]].astype(np.int64) - 1
rng = np.random.default_rng(0)
tr_idx, va_idx = [], []
for c in range(C):
    idx = np.where(all_sl == c)[0]
    rng.shuffle(idx)
    n_va = max(1, int(round(len(idx) * 0.2)))
    va_idx.extend(idx[:n_va].tolist())
    tr_idx.extend(idx[n_va:].tolist())
tr_idx = np.array(tr_idx); va_idx = np.array(va_idx)
sc_tr, sl_tr = all_sc[tr_idx], all_sl[tr_idx]
sc_va, sl_va = all_sc[va_idx], all_sl[va_idx]

# main probs on source val
p_va_main = src_probs(m, src.image, sc_va, t.patch_size)

# MLP heads on 3/5/7
post_va, post_t = [], []
for size in (3, 5, 7):
    f_tr = mean_spectra(src.image, sc_tr, src.image.shape[1], size)
    f_va = mean_spectra(src.image, sc_va, src.image.shape[1], size)
    f_t = mean_spectra(aligned, coords, W, size)
    outs_va, outs_t = [], []
    for sd in (0, 1, 2, 3, 4):
        torch.manual_seed(sd)
        net = torch.nn.Sequential(torch.nn.Linear(f_tr.shape[1], 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, C)).to(DEV)
        X = torch.from_numpy(f_tr).to(DEV); y = torch.from_numpy(sl_tr).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(250):
            opt.zero_grad(); loss = F.cross_entropy(net(X), y); loss.backward(); opt.step()
        with torch.no_grad():
            outs_va.append(F.softmax(net(torch.from_numpy(f_va).to(DEV)), 1).cpu().numpy())
            outs_t.append(F.softmax(net(torch.from_numpy(f_t).to(DEV)), 1).cpu().numpy())
    post_va.append(np.mean(outs_va, 0)); post_t.append(np.mean(outs_t, 0))
p_va_mlp = np.mean(post_va, 0); p_t_mlp = np.mean(post_t, 0)

# select eta on source val
best_eta, best_acc = 0.0, -1.0
accs = {}
for eta in GRID:
    p = (1 - eta) * p_va_main + eta * p_va_mlp
    acc = float((p.argmax(1) == sl_va).mean())
    accs[eta] = round(acc, 4)
    if acc > best_acc:
        best_acc, best_eta = acc, eta

p_t = (1 - best_eta) * base_t + best_eta * p_t_mlp
oa, aa, rec = ps.metrics(p_t, gtl, msk, C)
row = {"ckpt": a.ckpt.split("results_ablation_clean/")[-1], "sigma": sig,
       "src_val_acc": accs, "chosen_eta": best_eta,
       "oa": round(oa, 2), "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]}
print(json.dumps(row, ensure_ascii=False), flush=True)
with open(a.out, "a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
