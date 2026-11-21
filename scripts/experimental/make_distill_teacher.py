"""Precompute MS/S2 spectral-expert ensemble probabilities for the target pool (distillation teacher)."""
import argparse
import sys

import numpy as np
import torch
import torch.utils.data as data

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, spatially_stratified_subset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--pct", type=float, default=0.2)
ap.add_argument("--spc", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--fused", action="store_true")
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
t = ck["args"]
if isinstance(t, dict):
    t = argparse.Namespace(**t)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
coords_all = np.argwhere(np.linalg.norm(aligned, axis=-1) > 0)
H, W = aligned.shape[:2]
subset = spatially_stratified_subset(coords_all, maximum=int(t.target_train_max_samples),
                                     seed=a.seed + 17, grid_size=int(getattr(t, "target_sampling_grid", 30)),
                                     stratified_fraction=float(getattr(t, "target_sampling_stratified_fraction", 0.82)))
tcoords = coords_all[subset]
print("target pool", tcoords.shape, flush=True)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0,
                              per_class_fraction=a.pct)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
print("source labels", len(sc), flush=True)

ms = []
for size in (3, 5, 7):
    fs = mean_spectra(src.image, sc, src.image.shape[1], size)
    ft = mean_spectra(aligned, tcoords, W, size)
    ms.append(mv.train_mlp_multi(fs, sl, ft, C))
p_ms = np.mean(ms, 0)
p_s2 = mv.train_mlp_multi(mean_std_spectra(src.image, sc, src.image.shape[1]), sl,
                          mean_std_spectra(aligned, tcoords, W), C)
p = 0.8 * p_ms + 0.2 * p_s2
if a.fused:
    # full inference-time fusion: smoothed base + MS/S2 sequential fusion
    coords_valid = np.argwhere(np.linalg.norm(aligned, axis=-1) > 0)
    lg = ps.infer_logits(m, aligned, coords_valid, t.patch_size).numpy()
    prob = torch.softmax(torch.from_numpy(lg), 1).numpy()
    grid = ps.gaussian_map(prob, coords_valid, H, W, sigma=ps.adaptive_sigma(t))
    base_all = grid[coords_valid[:, 0], coords_valid[:, 1]]
    cmap_all = {tuple(c): i for i, c in enumerate(coords_valid.tolist())}
    base_pool = np.stack([base_all[cmap_all[tuple(c)]] for c in tcoords.tolist()])
    p = 0.8 * (0.6 * base_pool + 0.4 * p_ms) + 0.2 * p_s2
np.savez_compressed(a.out, coords=tcoords.astype(np.int64), probs=p.astype(np.float32))
print("saved", a.out, p.shape)
