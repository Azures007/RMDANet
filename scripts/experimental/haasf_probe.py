"""HAASF probe: heterogeneity-adaptive multi-scale spectral fusion (Pavia, eval-only)."""
import argparse
import itertools
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--spc", type=int, default=180)
ap.add_argument("--out", default="/root/autodl-tmp/haasf.jsonl")
a = ap.parse_args()

ck = torch.load(f"{ps.BASE}/pavia_adopted_s{a.seed}_seed{a.seed}/selected_model.pt",
                map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0

logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = F.softmax(torch.from_numpy(logits), 1).numpy()
sigma = ps.adaptive_sigma(t)
base = ps.gaussian_map(prob, coords, H, W, sigma=sigma)[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

# per-scale posteriors (3/5/7 mean spectra, 5 MLP each)
scale_probs = {}
for size in (3, 5, 7):
    fs = mean_spectra(src.image, sc, src.image.shape[1], size)
    ft = mean_spectra(aligned, coords, W, size)
    scale_probs[size] = mv.train_mlp_multi(fs, sl, ft, C)
    print("scale", size, "ready", flush=True)
    with open(a.out, "a", encoding="utf-8") as f:
        oa, aa, rec = ps.metrics((1 - 0.4) * base + 0.4 * scale_probs[size], gtl, msk, C)
        f.write(json.dumps({"method": f"single_scale_{size}", "oa": round(oa, 2),
                            "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]},
                           ensure_ascii=False) + "\n")
p_ms = np.mean([scale_probs[s] for s in (3, 5, 7)], axis=0)

# S2 contrast head (for best-config comparison)
s2s = mean_std_spectra(src.image, sc, src.image.shape[1])
s2t = mean_std_spectra(aligned, coords, W)
p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)
print("s2 ready", flush=True)

# ---------- heterogeneity ----------
def std_map(img, size=3):
    Hh, Ww, B = img.shape
    mean = np.empty((Hh, Ww, B), np.float32)
    sq = np.empty_like(mean)
    for b in range(B):
        band = img[:, :, b]
        mean[:, :, b] = uniform_filter(band, size=size, mode="nearest")
        sq[:, :, b] = uniform_filter(band * band, size=size, mode="nearest")
    std = np.sqrt(np.clip(sq - mean * mean, 0, None))
    idx = coords[:, 0] * W + coords[:, 1]
    return std.reshape(-1, B)[idx], mean.reshape(-1, B)[idx]


std3, mean3 = std_map(aligned, 3)
_, mean5 = std_map(aligned, 5)
center = aligned.reshape(-1, aligned.shape[-1])[coords[:, 0] * W + coords[:, 1]]
h_std = np.linalg.norm(std3, axis=1)
h_ctr = np.linalg.norm(center - mean5, axis=1)

def entropy(p):
    return -(p * np.log(np.clip(p, 1e-8, 1))).sum(1) / np.log(C)

h_unc = entropy(base.astype(np.float64))
top2 = np.sort(base, axis=1)[:, -2:]
h_margin = -(top2[:, 1] - top2[:, 0])

def z(x):
    return (x - x.mean()) / (x.std() + 1e-8)

h = z(h_std) + z(h_ctr) + z(h_unc) + z(h_margin)
h = (h - h.min()) / (h.max() - h.min() + 1e-8)

rows = []

def rep(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    row = {"seed": a.seed, "method": name, "oa": round(oa, 2), "aa": round(aa, 2),
           "per_class": [round(r, 1) for r in rec]}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    rows.append(row)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

rep("base_sigma", base)
rep("MS_equal_eta0.4", 0.6 * base + 0.4 * p_ms)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
rep("seq_MS_S2", seq)

# heterogeneity-adaptive scale weights: score_m = -alpha * h * lam_m
lam = {3: 1.0, 5: 0.0, 7: -1.0}
for alpha in (0.5, 1.0, 2.0, 4.0):
    scores = np.stack([-alpha * h * lam[s] for s in (3, 5, 7)], axis=1)
    g = np.exp(scores - scores.max(1, keepdims=True))
    g = g / g.sum(1, keepdims=True)
    p_gate = sum(g[:, i:i + 1] * scale_probs[s] for i, s in enumerate((3, 5, 7)))
    rep(f"HAASF_ms_alpha{alpha}_eta0.4", 0.6 * base + 0.4 * p_gate)
    rep(f"HAASF_seq+alpha{alpha}", 0.8 * (0.6 * base + 0.4 * p_gate) + 0.2 * p_s2)

print(json.dumps(rows, ensure_ascii=False))
