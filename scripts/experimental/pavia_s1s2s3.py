import os
"""Pavia S1+S2+S3 (seed1237): larger scales (3/5/7/9/11), local-contrast features, kNN head."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEED = 1237
ETA = 0.4


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_std_spectra(img, coords, W, size):
    H = img.shape[0]
    C = img.shape[2]
    mean = np.empty((H, img.shape[1], C), dtype=np.float32)
    sq = np.empty_like(mean)
    for b in range(C):
        band = img[:, :, b]
        mean[:, :, b] = uniform_filter(band, size=size, mode="nearest")
        sq[:, :, b] = uniform_filter(band * band, size=size, mode="nearest")
    var = np.clip(sq - mean * mean, 0.0, None)
    std = np.sqrt(var)
    flat_m = mean.reshape(-1, C)[coords[:, 0] * W + coords[:, 1]]
    flat_s = std.reshape(-1, C)[coords[:, 0] * W + coords[:, 1]]
    # center - mean contrast
    center = img.reshape(-1, C)[coords[:, 0] * W + coords[:, 1]]
    contrast = center - flat_m
    return np.concatenate([flat_m, flat_s, contrast], axis=1)


def knn_post(src_feat, src_lab, tgt_feat, C, k=10, temp=0.1):
    sim = tgt_feat @ src_feat.T
    top = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    out = np.zeros((tgt_feat.shape[0], C), dtype=np.float32)
    for i in range(tgt_feat.shape[0]):
        idx = top[i]
        s = sim[i, idx]
        w = np.exp((s - s.max()) / temp)
        w = w / w.sum()
        for j, lab in zip(w, src_lab[idx]):
            out[i, lab] += j
    return out


ck = torch.load(f"{BASE}/pavia_adopted_s{SEED}_seed{SEED}/selected_model.pt", map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0
logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = F.softmax(torch.from_numpy(logits), 1).numpy()
pm = ps.gaussian_map(prob, coords, H, W)
base = pm[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=SEED + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

rows = []
def add(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    rows.append({"method": name, "oa": round(oa, 2), "aa": round(aa, 2),
                 "per_class": [round(r, 1) for r in rec]})
    print(f"{name:22s} OA={oa:.2f} AA={aa:.2f}", flush=True)

# S1: larger scales
post_s1 = []
for size in (3, 5, 7, 9, 11):
    s_feat = mean_spectra(src.image, sc, src.image.shape[1], size)
    t_feat = mean_spectra(aligned, coords, W, size)
    p = mv.train_mlp_multi(s_feat, sl, t_feat, C)
    post_s1.append(p)
    add(f"S1_scale{size}", (1 - ETA) * base + ETA * p)
p_s1 = np.mean(post_s1, axis=0)
add("S1_all_scales", (1 - ETA) * base + ETA * p_s1)

# S2: local contrast features (3x3)
s2_src = mean_std_spectra(src.image, sc, src.image.shape[1], 3)
s2_tgt = mean_std_spectra(aligned, coords, W, 3)
p_s2 = mv.train_mlp_multi(l2n(s2_src), sl, l2n(s2_tgt), C)
add("S2_contrast", (1 - ETA) * base + ETA * p_s2)

# S3: kNN head on 3x3 mean spectra
s3_src = mean_spectra(src.image, sc, src.image.shape[1], 3)
s3_tgt = mean_spectra(aligned, coords, W, 3)
p_s3 = knn_post(s3_src, sl, s3_tgt, C)
add("S3_knn", (1 - ETA) * base + ETA * p_s3)

# combined
p_all = (p_s1 + p_s2 + p_s3) / 3.0
add("S123_combined", (1 - ETA) * base + ETA * p_all)

with open("/root/autodl-tmp/s1s2s3_results.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print("done seed", SEED)
