import os
"""Generic multi-scale neighborhood spectral head eval (Houston / HyRANK / Pavia).

Gaussian sigma follows the repo rule: sigma = clip(round((60 - gsd*patch)/20), 0, 3).
Usage: python eval_ms_generic.py --ckpt PATH --eta 0.4 --out results.jsonl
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
import pavia_multiview_mlp as mv  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_spectra(img, coords, W, size):
    H = img.shape[0]
    tmp = np.empty((H, img.shape[1], img.shape[2]), dtype=np.float32)
    for b in range(img.shape[2]):
        tmp[:, :, b] = uniform_filter(img[:, :, b], size=size, mode="nearest")
    flat = tmp.reshape(-1, img.shape[2])[coords[:, 0] * W + coords[:, 1]]
    return l2n(flat)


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
ap.add_argument("--eta", type=float, default=0.4)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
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

gsd = gsd_of(t)
patch = int(t.patch_size)
sig = float(max(0.0, min(3.0, round((60.0 - gsd * patch) / 20.0)))) if gsd > 0 else 0.0
pm = np.zeros((H, W, C), dtype=np.float32)
pm[coords[:, 0], coords[:, 1]] = prob.astype(np.float32)
if sig > 0:
    for c in range(C):
        pm[:, :, c] = gaussian_filter(pm[:, :, c], sigma=sig, mode="nearest")
base = pm[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=1237 + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
post = []
for size in (3, 5, 7):
    s_feat = mean_spectra(src.image, sc, src.image.shape[1], size)
    t_feat = mean_spectra(aligned, coords, W, size)
    post.append(mv.train_mlp_multi(s_feat, sl, t_feat, C))
p_ms = np.mean(post, axis=0)

def add(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    row = {"ckpt": a.ckpt.split("results_ablation_clean/")[-1], "method": name,
           "oa": round(oa, 2), "aa": round(aa, 2), "sig": sig, "n_classes": C,
           "per_class": [round(r, 1) for r in rec]}
    print(name, "OA=", round(oa, 2), "AA=", round(aa, 2), "sigma=", sig, flush=True)
    return row

rows = [add("gaussian", base), add(f"msHead_eta{a.eta}", (1 - a.eta) * base + a.eta * p_ms)]
with open(a.out, "a", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
