"""PG-DSS probe: band-group discriminability x PRAT style stability (source-only).

For contiguous band groups:
  J(G)   = tr(S_B)/tr(S_W) on raw source spectra
  drift  = relative L2 change after PRAT styling
  acc    = 5-fold logistic regression trained on raw source -> tested on PRAT-styled source
Compare stable/discriminative groups with the full-band baseline.
No target GT is used anywhere.
"""
import argparse
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
from data import coordinates_from_mask, budgeted_source_split, load_source_scene  # noqa: E402
from prat import PhaseReliabilityResidualAmplitudeTransfer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--patch", type=int, default=7)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--strength", type=float, default=0.2)
ap.add_argument("--out", default="/root/autodl-tmp/pgdss_probe.json")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
src = load_source_scene(
    "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia",
    "paviaU", 7, normalize_mode="l2")
gt = src.ground_truth
tr, _ = budgeted_source_split(gt, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
B = src.image.shape[-1]


def patches(img, cs, p):
    pad = p // 2
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    out = np.stack([padded[r:r + p, c:c + p] for r, c in cs])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


x_src = patches(src.image, sc, a.patch)  # [N,C,p,p]

# target patches to warm the PRAT reference (no target labels used)
valid = np.linalg.norm(src.image, axis=-1) > 0  # placeholder; use random target-like style from source? need target image
from data import load_target_image_only, align_target_bands  # noqa: E402
tgt = load_target_image_only(
    "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia",
    "paviaC", normalize_mode="l2")
aligned, _ = align_target_bands(src.image, tgt.image, strength=0.1, renormalize=True)
tv = np.argwhere(np.linalg.norm(aligned, axis=-1) > 0)
tcoords = tv[rng.choice(len(tv), size=min(256, len(tv)), replace=False)]
x_tgt = patches(aligned, tcoords, a.patch)

prat = PhaseReliabilityResidualAmplitudeTransfer(bands=B, patch_size=a.patch, mode="full")
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
prat = prat.to(dev)
with torch.no_grad():
    for _ in range(4):
        prat(x_src[:64].to(dev), x_tgt.to(dev), a.strength)
    styled = []
    for i in range(0, len(x_src), 64):
        s, _ = prat(x_src[i:i + 64].to(dev), x_tgt.to(dev), a.strength)
        styled.append(s.cpu())
styled = torch.cat(styled, 0)

# center spectra (band features) for raw and styled
def center(x):
    p = x.shape[-1] // 2
    return x[:, :, p, p].numpy()


raw = center(x_src)
sty = center(styled)


def group_stats(raw, sty, sl, idx):
    X, Xs = raw[:, idx], sty[:, idx]
    # J = tr(SB)/tr(SW)
    mu = X.mean(0)
    SB = np.zeros((len(idx), len(idx)))
    SW = np.zeros_like(SB)
    for c in np.unique(sl):
        Xc = X[sl == c]
        m = Xc.mean(0)
        d = (m - mu)[:, None]
        SB += len(Xc) * (d @ d.T)
        Z = Xc - m
        SW += Z.T @ Z
    J = np.trace(SB) / (np.trace(SW) + 1e-8)
    drift = float(np.linalg.norm(X - Xs) / (np.linalg.norm(X) + 1e-8))
    # cross-style accuracy: train raw -> test styled
    accs = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr_i, te_i in skf.split(X, sl):
        clf = LogisticRegression(max_iter=2000).fit(X[tr_i], sl[tr_i])
        accs.append(float((clf.predict(Xs[te_i]) == sl[te_i]).mean()))
    return J, drift, float(np.mean(accs))


groups = []
for s in range(0, B - a.group + 1, a.stride):
    idx = list(range(s, s + a.group))
    J, drift, acc = group_stats(raw, sty, sl, idx)
    groups.append({"bands": [s, s + a.group - 1], "J": round(float(J), 4),
                   "drift": round(drift, 4), "style_acc": round(acc, 4)})

full_J, full_drift, full_acc = group_stats(raw, sty, sl, list(range(B)))
res = {"seed": a.seed, "patch": a.patch, "strength": a.strength,
       "full": {"J": round(float(full_J), 4), "drift": round(full_drift, 4),
                "style_acc": round(full_acc, 4)},
       "groups": groups}

# stable & discriminative subset
J_med = float(np.median([g["J"] for g in groups]))
drift_med = float(np.median([g["drift"] for g in groups]))
stable_idx = sorted({b for g in groups if g["drift"] <= drift_med and g["J"] >= J_med
                     for b in range(g["bands"][0], g["bands"][1] + 1)})
unstable_idx = sorted({b for g in groups if g["drift"] > drift_med
                       for b in range(g["bands"][0], g["bands"][1] + 1)})
sub = {}
for name, idx in (("stable_subset", stable_idx), ("unstable_subset", unstable_idx)):
    if idx:
        J, drift, acc = group_stats(raw, sty, sl, idx)
        sub[name] = {"bands_n": len(idx), "J": round(float(J), 4),
                     "drift": round(drift, 4), "style_acc": round(acc, 4)}
res["subsets"] = sub
res["median_J"] = round(J_med, 4)
res["median_drift"] = round(drift_med, 4)

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "groups"}, ensure_ascii=False, indent=1))
print("top-J groups:", sorted(groups, key=lambda g: -g["J"])[:3])
print("top-stable groups:", sorted(groups, key=lambda g: g["drift"])[:3])
print("best style-acc groups:", sorted(groups, key=lambda g: -g["style_acc"])[:3])
