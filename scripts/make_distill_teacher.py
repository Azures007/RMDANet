"""Precompute MS/S2 spectral-expert ensemble probabilities for the target pool (distillation teacher)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "core"))

from data import (  # noqa: E402
    align_target_bands,
    budgeted_source_split,
    coordinates_from_mask,
    load_source_scene,
    load_target_image_only,
    spatially_stratified_subset,
)

from scipy.ndimage import uniform_filter  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
MLP_SEEDS = [0, 1, 2, 3, 4]


def l2n(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def mean_spectra(img, coords, W, size):
    H = img.shape[0]
    tmp = np.empty((H, img.shape[1], img.shape[2]), dtype=np.float32)
    for b in range(img.shape[2]):
        tmp[:, :, b] = uniform_filter(img[:, :, b], size=size, mode="nearest")
    flat = tmp.reshape(-1, img.shape[2])[coords[:, 0] * W + coords[:, 1]]
    return l2n(flat)


def train_mlp_multi(src_feat, src_lab, tgt_feat, C, seeds=MLP_SEEDS, epochs=250):
    outs = []
    for sd in seeds:
        torch.manual_seed(sd)
        net = torch.nn.Sequential(torch.nn.Linear(src_feat.shape[1], 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, C)).to(DEV)
        X = torch.from_numpy(src_feat).to(DEV)
        y = torch.from_numpy(src_lab).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(net(X), y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = F.softmax(net(torch.from_numpy(tgt_feat).to(DEV)), 1).cpu().numpy()
        outs.append(p)
    return np.mean(outs, axis=0)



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
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--dataset", default="pavia", choices=["pavia", "houston", "hyrank"])
ap.add_argument("--data-path", required=True)
ap.add_argument("--pct", type=float, default=0.0)
ap.add_argument("--spc", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.spc > 0 and a.pct > 0:
    print(f"[teacher] both spc={a.spc} and pct={a.pct} set; using spc (pct ignored)")
    a.pct = 0.0

import trainer as _tr  # noqa: E402
_p = _tr.build_parser()
_p.add_argument("--dataset", default=a.dataset)
_p = _tr.load_config_into_args(_p.parse_args(["--dataset", a.dataset]), str(
    ROOT / "datasets" / a.dataset / "config.yaml"))
t = _p
t.data_path = a.data_path
src = load_source_scene(a.data_path, t.source_name, int(t.num_classes), normalize_mode="l2")
tgt = load_target_image_only(a.data_path, t.target_name, normalize_mode="l2")
aligned, _ = align_target_bands(src.image, tgt.image, strength=float(t.band_alignment_strength),
                               renormalize=True)
m = None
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
    ms.append(train_mlp_multi(fs, sl, ft, C))
p_ms = np.mean(ms, 0)
p_s2 = train_mlp_multi(mean_std_spectra(src.image, sc, src.image.shape[1]), sl,
                          mean_std_spectra(aligned, tcoords, W), C)
p = 0.8 * p_ms + 0.2 * p_s2
np.savez_compressed(a.out, coords=tcoords.astype(np.int64), probs=p.astype(np.float32))
print("saved", a.out, p.shape)
