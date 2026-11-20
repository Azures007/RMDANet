import os
"""Evaluate Pavia multiscale neigh head (3/5/7 mean spectra, 5-MLP ensemble) at eta=0.4
with configurable source budget per class."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
from pavia_n1n2 import mean_spectra  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--spc", type=int, default=200)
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
base = ps.gaussian_map(prob, coords, H, W)[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
print(f"seed={a.seed} source samples={len(sc)} classes={sorted(set(sl.tolist()))}", flush=True)

post = []
for size in (3, 5, 7):
    s_feat = mean_spectra(src.image, sc, src.image.shape[1], size)
    t_feat = mean_spectra(aligned, coords, W, size)
    post.append(mv.train_mlp_multi(s_feat, sl, t_feat, C))
p_ms = np.mean(post, axis=0)
p = (1.0 - a.eta) * base + a.eta * p_ms
oa, aa, rec = ps.metrics(p, gtl, msk, C)
print(f"seed={a.seed} spc={a.spc} eta={a.eta} OA={oa:.2f} AA={aa:.2f}", flush=True)
rows = [{"seed": a.seed, "spc": a.spc, "eta": a.eta, "oa": round(oa, 2), "aa": round(aa, 2),
         "per_class": [round(r, 1) for r in rec]}]
with open(a.out, "a", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
