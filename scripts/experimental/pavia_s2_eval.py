import os
"""Pavia S2 (local-contrast spectral head) eval for a given seed.

Features: 3x3 neighborhood mean spectrum, std spectrum, center-minus-mean; MLP 5-ensemble;
fused with Gaussian base at eta=0.4.
"""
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
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
ETA = 0.4
SEED = int(sys.argv[1])


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_std_spectra(img, coords, W, size=3):
    H = img.shape[0]
    C = img.shape[2]
    mean = np.empty((H, img.shape[1], C), dtype=np.float32)
    sq = np.empty_like(mean)
    for b in range(C):
        band = img[:, :, b]
        mean[:, :, b] = uniform_filter(band, size=size, mode="nearest")
        sq[:, :, b] = uniform_filter(band * band, size=size, mode="nearest")
    std = np.sqrt(np.clip(sq - mean * mean, 0.0, None))
    idx = coords[:, 0] * W + coords[:, 1]
    flat_m = mean.reshape(-1, C)[idx]
    flat_s = std.reshape(-1, C)[idx]
    center = img.reshape(-1, C)[idx]
    return np.concatenate([flat_m, flat_s, center - flat_m], axis=1)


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

s_src = l2n(mean_std_spectra(src.image, sc, src.image.shape[1]))
s_tgt = l2n(mean_std_spectra(aligned, coords, W))
p_s2 = mv.train_mlp_multi(s_src, sl, s_tgt, C)
p = (1 - ETA) * base + ETA * p_s2
oa, aa, rec = ps.metrics(p, gtl, msk, C)
row = {"seed": SEED, "method": "S2_contrast", "oa": round(oa, 2), "aa": round(aa, 2),
       "per_class": [round(r, 1) for r in rec]}
print(json.dumps(row, ensure_ascii=False), flush=True)
with open("/root/autodl-tmp/s2_results.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
