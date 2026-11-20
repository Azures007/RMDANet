"""Round-3 eval helpers: TTA / AdaBN / source-CV meta fusion (label-free).

Usage:
  python eval_round3.py --seed 1237 --ckpt <pt> --out <json> [--tta] [--adabn] [--meta]
Writes base / fusion / (meta) metrics. Never reads target GT for any decision.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.utils.data as data

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import (PatchDataset, budgeted_source_split, coordinates_from_mask,
                  load_target_ground_truth_only)  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--spc", type=int, default=180)
ap.add_argument("--out", required=True)
ap.add_argument("--tta", action="store_true")
ap.add_argument("--adabn", action="store_true")
ap.add_argument("--meta", action="store_true")
a = ap.parse_args()
if a.tta:
    os.environ["TTA_FLIP"] = "1"

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0

if a.adabn:
    # label-free BN statistic adaptation on target patches
    ld = data.DataLoader(PatchDataset(aligned, coords, patch_size=t.patch_size, labels=None, augment=False),
                         batch_size=256, shuffle=True, num_workers=2)
    m.train()
    with torch.no_grad():
        for i, x in enumerate(ld):
            xb = x[0] if isinstance(x, (list, tuple)) else x
            m(xb.to(ps.DEV))
            if i >= 300:
                break
    m.eval()
    print("adabn done", flush=True)

logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = torch.softmax(torch.from_numpy(logits), 1).numpy()
base = ps.gaussian_map(prob, coords, H, W, sigma=ps.adaptive_sigma(t))[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

res = {"seed": a.seed, "tta": bool(a.tta), "adabn": bool(a.adabn)}

def add(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    res[name] = {"oa": round(oa, 2), "aa": round(aa, 2),
                 "per_class": [round(v, 1) for v in rec]}
    print(name, res[name], flush=True)


add("base", base)

# spectral heads (full source)
ms_heads = []
for size in (3, 5, 7):
    fs = mean_spectra(src.image, sc, src.image.shape[1], size)
    ft = mean_spectra(aligned, coords, W, size)
    ms_heads.append(mv.train_mlp_multi(fs, sl, ft, C))
p_ms = np.mean(ms_heads, 0)
s2s = mean_std_spectra(src.image, sc, src.image.shape[1])
s2t = mean_std_spectra(aligned, coords, W)
p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
add("fusion", seq)

if a.meta:
    # source 5-fold OOF predictions of base / MS / S2, then grid-search weights
    infer_src = ps.infer_logits(m, src.image, sc, t.patch_size).numpy()
    psrc = torch.softmax(torch.from_numpy(infer_src), 1).numpy()
    rng = np.random.default_rng(0)
    oof = np.zeros((len(sc), C, 3), dtype=np.float32)
    for c in range(C):
        idx = np.where(sl == c)[0]
        rng.shuffle(idx)
        folds = np.array_split(idx, 5)
        for k in range(5):
            te = folds[k]
            trn = np.concatenate([f for j, f in enumerate(folds) if j != k])
            oof[te, :, 0] = psrc[te]
            fs = mean_spectra(src.image, sc[trn], src.image.shape[1], 5)
            oof[te, :, 1] = mv.train_mlp_multi(fs, sl[trn], mean_spectra(src.image, sc[te], src.image.shape[1], 5), C)
            s2tr = mean_std_spectra(src.image, sc[trn], src.image.shape[1])
            oof[te, :, 2] = mv.train_mlp_multi(s2tr, sl[trn], mean_std_spectra(src.image, sc[te], src.image.shape[1]), C)
    best_w, best_oa = (0.6, 0.2, 0.2), -1.0
    for w1 in np.arange(0.0, 1.01, 0.1):
        for w2 in np.arange(0.0, 1.01 - w1 + 1e-9, 0.1):
            w3 = 1.0 - w1 - w2
            p = w1 * oof[:, :, 0] + w2 * oof[:, :, 1] + w3 * oof[:, :, 2]
            oa = float((p.argmax(1) == sl).mean() * 100)
            if oa > best_oa:
                best_oa, best_w = oa, (float(w1), float(w2), float(w3))
    p_meta = best_w[0] * base + best_w[1] * p_ms + best_w[2] * p_s2
    res["meta_weights"] = best_w
    res["meta_source_oa"] = round(best_oa, 2)
    add("meta", p_meta)

with open(a.out, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
print("saved", a.out)
