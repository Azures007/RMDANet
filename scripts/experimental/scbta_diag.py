"""D1 + D2 offline probes (Pavia seed1237, no training of the main model).

D1: SCC shared-class compatibility separation
    s_i = max_c cos(f_i, mu_s^c), per-class threshold tau_c from 5-fold source CV,
    q_i = sigmoid((s_i - tau_c)/T_q).  Report AUC(labeled vs unlabeled), q stats.

D2: CABTE-lite independent head
    center-anchored, SAM/distance-weighted 5x5 neighbourhood spectrum; MLP head on
    source labels; fuse and compare with the current best pipeline.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import (PatchDataset, budgeted_source_split, coordinates_from_mask,
                  load_target_ground_truth_only)  # noqa: E402
import torch.utils.data as data  # noqa: E402

DEV = ps.DEV
SEED = 1237
SPC = 180
OUT = "/root/autodl-tmp/scbta_diag.json"

ck = torch.load(f"{ps.BASE}/pavia_adopted_s{SEED}_seed{SEED}/selected_model.pt",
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

# features for target + source
def infer_features(img, cs):
    ld = data.DataLoader(PatchDataset(img, cs, patch_size=t.patch_size, labels=None, augment=False),
                         batch_size=512, shuffle=False, num_workers=2)
    feats = []
    with torch.no_grad():
        for x in ld:
            xb = x[0] if isinstance(x, (list, tuple)) else x
            feats.append(m(xb.to(DEV)).features.float().cpu().numpy())
    return np.concatenate(feats, 0)


tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=SEED + 11,
                              samples_per_class=SPC, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
f_src = infer_features(src.image, sc)
f_tgt = infer_features(aligned, coords)
print("features", f_src.shape, f_tgt.shape, flush=True)

# ---------------- D1: SCC ----------------
def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

fn_src = l2n(f_src)
fn_tgt = l2n(f_tgt)
protos = np.stack([l2n(fn_src[sl == c].mean(0, keepdims=True))[0] if (sl == c).any() else np.zeros(fn_src.shape[1])
                   for c in range(C)])

# per-class source CV thresholds
rng = np.random.default_rng(0)
tau = np.zeros(C, dtype=np.float64)
tscale = np.zeros(C, dtype=np.float64)
for c in range(C):
    idx_c = np.where(sl == c)[0]
    rng.shuffle(idx_c)
    folds = np.array_split(idx_c, 5)
    held = []
    for k in range(5):
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != k])
        proto = l2n(fn_src[train_idx].mean(0, keepdims=True))[0]
        held.append(fn_src[folds[k]] @ proto)
    held = np.concatenate(held)
    tau[c] = float(np.percentile(held, 5))
    tscale[c] = float(held.std() + 1e-6)

sim = fn_tgt @ protos.T          # [N, C]
s = sim.max(1)
arg = sim.argmax(1)
Tc = tscale[arg]
Tq = 0.10
q = 1.0 / (1.0 + np.exp(-(s - tau[arg]) / np.maximum(Tc, 1e-6) / Tq))

d1 = {
    "n_valid": int(len(coords)), "n_labeled": int(msk.sum()),
    "auc_s_labeled_vs_unlabeled": float(roc_auc_score(msk.astype(int), s)),
    "auc_q_labeled_vs_unlabeled": float(roc_auc_score(msk.astype(int), q)),
    "labeled_q_mean": float(q[msk].mean()), "unlabeled_q_mean": float(q[~msk].mean()),
    "labeled_frac_q_lt_0.5": float((q[msk] < 0.5).mean()),
    "unlabeled_frac_q_lt_0.5": float((q[~msk] < 0.5).mean()),
    "per_class_labeled_frac_q_lt_0.5": {},
    "tau": tau.tolist(),
}
for c in range(C):
    sel = msk & (gtl == c)
    if sel.sum():
        d1["per_class_labeled_frac_q_lt_0.5"][c] = float((q[sel] < 0.5).mean())
print("D1:", json.dumps(d1, ensure_ascii=False)[:800], flush=True)

# ---------------- D2: CABTE-lite head ----------------
Wn = 5
pad = Wn // 2


def cabte_features(img, cs):
    """Center-anchored SAM/distance weighted 5x5 neighbourhood spectra."""
    B = img.shape[-1]
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    center = img[cs[:, 0], cs[:, 1]].astype(np.float32)
    cn = l2n(center.astype(np.float64))
    num = np.zeros_like(center)
    den = np.zeros(len(cs), dtype=np.float64)
    sig_d, sig_sam = 1.2, 0.12
    for dr in range(-pad, pad + 1):
        for dc in range(-pad, pad + 1):
            if dr == 0 and dc == 0:
                # center already included via residual; add with weight 1
                w = np.ones(len(cs))
            else:
                shifted = padded[cs[:, 0] + pad + dr, cs[:, 1] + pad + dc].astype(np.float32)
                sn = l2n(shifted.astype(np.float64))
                cos = np.clip((cn * sn).sum(1), -1, 1)
                sam = np.arccos(cos)
                w = np.exp(-(dr * dr + dc * dc) / (2 * sig_d * sig_d)) * np.exp(-(sam * sam) / (2 * sig_sam * sig_sam))
            num += w[:, None] * shifted.astype(np.float32) if (dr != 0 or dc != 0) else w[:, None] * center
            den += w
    neigh = num / np.maximum(den, 1e-8)[:, None]
    return np.concatenate([center, l2n(neigh.astype(np.float32)).astype(np.float32), (neigh - center)], axis=1)


src_cab = cabte_features(src.image, sc).astype(np.float32)
tgt_cab = cabte_features(aligned, coords).astype(np.float32)
print("cabte features", src_cab.shape, tgt_cab.shape, flush=True)
p_cab = mv.train_mlp_multi(src_cab, sl, tgt_cab, C)

# references
post = []
for size in (3, 5, 7):
    fs = mean_spectra(src.image, sc, src.image.shape[1], size)
    ft = mean_spectra(aligned, coords, W, size)
    post.append(mv.train_mlp_multi(fs, sl, ft, C))
p_ms = np.mean(post, 0)
s2s = mean_std_spectra(src.image, sc, src.image.shape[1])
s2t = mean_std_spectra(aligned, coords, W)
p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2

rows = []
def rep(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    row = {"method": name, "oa": round(oa, 2), "aa": round(aa, 2),
           "per_class": [round(r, 1) for r in rec]}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    rows.append(row)

rep("base_sigma", base)
rep("seq_MS_S2", seq)
rep("cabte_only", p_cab)
for eta in (0.2, 0.3, 0.4):
    rep(f"base+cabte_eta{eta}", (1 - eta) * base + eta * p_cab)
for eta in (0.1, 0.2):
    rep(f"seq+cabte_eta{eta}", (1 - eta) * seq + eta * p_cab)

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"D1": d1, "D2": rows}, fh, ensure_ascii=False, indent=1)
print("saved", OUT)
