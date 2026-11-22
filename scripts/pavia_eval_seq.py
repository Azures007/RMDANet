import os
"""Pavia sequential fusion (MS eta .4 -> S2 eta .2) with configurable source budget."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV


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
    fm = mean.reshape(-1, C)[idx]
    fs = std.reshape(-1, C)[idx]
    ct = img.reshape(-1, C)[idx]
    return np.concatenate([fm, fs, ct - fm], axis=1)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--spc", type=int, default=180)
ap.add_argument("--pct", type=float, default=0.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
_t_seed = getattr(argparse.Namespace(**ck["args"]) if isinstance(ck["args"], dict) else ck["args"], "seed", None)
if _t_seed is not None:
    assert int(_t_seed) == int(a.seed), f"checkpoint seed {_t_seed} != requested {a.seed}"
m, aligned, t, src = ps.build(ck)
_ck_spc = getattr(t, "source_samples_per_class", None)
_ck_frac = getattr(t, "source_budget_train_fraction", None)
if _ck_frac is not None and abs(float(_ck_frac) - 1.0) > 1e-9:
    raise SystemExit(
        f"checkpoint used source_budget_train_fraction={_ck_frac}; the spectral head "
        "recipe assumes all budget labels are used for training (1.0)")
if _ck_spc is not None:
    assert int(_ck_spc) == int(a.spc), (
        f"checkpoint trained with {_ck_spc} labels/class but --spc={a.spc}; "
        "the spectral head would use a different label budget")
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = F.softmax(torch.from_numpy(logits), 1).numpy()
_sigma = ps.adaptive_sigma(t)
base = ps.gaussian_map(prob, coords, H, W, sigma=_sigma)[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0,
                              per_class_fraction=a.pct)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
print(f"source samples={len(sc)}", flush=True)

post = []
for size in (3, 5, 7):
    f_s = mean_spectra(src.image, sc, src.image.shape[1], size)
    f_t = mean_spectra(aligned, coords, W, size)
    post.append(mv.train_mlp_multi(f_s, sl, f_t, C))
p_ms = np.mean(post, axis=0)

s2s = l2n(mean_std_spectra(src.image, sc, src.image.shape[1]))
s2t = l2n(mean_std_spectra(aligned, coords, W))
p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)

p1 = 0.6 * base + 0.4 * p_ms
p = 0.8 * p1 + 0.2 * p_s2
# Target GT is opened only now, after all probabilities are frozen, for scoring.
gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0
oa, aa, rec = ps.metrics(p, gtl, msk, C)
row = {"seed": a.seed, "spc": a.spc, "method": "seq_MS04_S202", "oa": round(oa, 2),
       "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]}
print(json.dumps(row, ensure_ascii=False), flush=True)
with open(a.out, "a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
