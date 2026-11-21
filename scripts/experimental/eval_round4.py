"""Round-4 eval-only variants: heterogeneous heads / PCA-denoised heads / SHOT-TTA."""
import argparse
import copy
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import (PatchDataset, budgeted_source_split, coordinates_from_mask,
                  load_target_ground_truth_only)  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--spc", type=int, default=180)
ap.add_argument("--out", required=True)
ap.add_argument("--heads", action="store_true")
ap.add_argument("--denoise", action="store_true")
ap.add_argument("--shot", action="store_true")
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0
sigma = ps.adaptive_sigma(t)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

res = {"seed": a.seed}


def add(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    res[name] = {"oa": round(oa, 2), "aa": round(aa, 2), "per_class": [round(v, 1) for v in rec]}
    print(name, res[name], flush=True)


def base_prob(model):
    lg = ps.infer_logits(model, aligned, coords, t.patch_size).numpy()
    p = torch.softmax(torch.from_numpy(lg), 1).numpy()
    return ps.gaussian_map(p, coords, H, W, sigma=sigma)[coords[:, 0], coords[:, 1]].astype(np.float64)


base = base_prob(m)
add("base", base)

# reference fusion
ms_heads = []
for size in (3, 5, 7):
    ms_heads.append(mv.train_mlp_multi(mean_spectra(src.image, sc, src.image.shape[1], size),
                                       sl, mean_spectra(aligned, coords, W, size), C))
p_ms = np.mean(ms_heads, 0)
p_s2 = mv.train_mlp_multi(mean_std_spectra(src.image, sc, src.image.shape[1]), sl,
                          mean_std_spectra(aligned, coords, W), C)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
add("fusion", seq)

# ---- heterogeneous heads (SVM / RF / kNN on 5x5 mean spectra) ----
if a.heads:
    fs = mean_spectra(src.image, sc, src.image.shape[1], 5)
    ft = mean_spectra(aligned, coords, W, 5)
    probs = []
    svm = SVC(C=10.0, gamma="scale", probability=True, random_state=0).fit(fs, sl)
    probs.append(svm.predict_proba(ft))
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(fs, sl)
    probs.append(rf.predict_proba(ft))
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(fs, sl)
    probs.append(knn.predict_proba(ft))
    p_heads = np.mean(probs, 0)
    add("heads_only", p_heads)
    add("base+heads_eta0.3", 0.7 * base + 0.3 * p_heads)
    add("seq+heads_eta0.2", 0.8 * seq + 0.2 * p_heads)
    add("seq+heads_eta0.3", 0.7 * seq + 0.3 * p_heads)

# ---- PCA-denoised spectral heads ----
if a.denoise:
    rng = np.random.default_rng(0)
    n_s = min(20000, len(sc) * 4)
    s_idx = rng.choice(len(sc), min(len(sc), n_s), replace=False)
    t_idx = rng.choice(len(coords), min(20000, len(coords)), replace=False)
    pool = np.concatenate([src.image[sc[s_idx, 0], sc[s_idx, 1]],
                           aligned[coords[t_idx, 0], coords[t_idx, 1]]], 0)
    pca = PCA(n_components=40, random_state=0).fit(pool)
    src_dn = pca.transform(src.image.reshape(-1, src.image.shape[-1])).reshape(
        src.image.shape[0], src.image.shape[1], 40).astype(np.float32)
    tgt_dn = pca.transform(aligned.reshape(-1, aligned.shape[-1])).reshape(H, W, 40).astype(np.float32)
    ms_dn = []
    for size in (3, 5, 7):
        ms_dn.append(mv.train_mlp_multi(mean_spectra(src_dn, sc, 40, size), sl,
                                        mean_spectra(tgt_dn, coords, W, size), C))
    p_ms_dn = np.mean(ms_dn, 0)
    p_s2_dn = mv.train_mlp_multi(mean_std_spectra(src_dn, sc, 40), sl,
                                 mean_std_spectra(tgt_dn, coords, W), C)
    seq_dn = 0.8 * (0.6 * base + 0.4 * p_ms_dn) + 0.2 * p_s2_dn
    add("denoise_fusion", seq_dn)

# ---- SHOT-style TTA (BN + classifier fine-tune, pseudo labels + entropy) ----
if a.shot:
    model = copy.deepcopy(m)
    for prm in model.parameters():
        prm.requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d) or isinstance(mod, torch.nn.BatchNorm1d):
            for prm in mod.parameters():
                prm.requires_grad_(True)
    clf = getattr(model, "classifier", None)
    if clf is not None:
        for prm in clf.parameters():
            prm.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3)
    ld = data.DataLoader(PatchDataset(aligned, coords, patch_size=t.patch_size, labels=None, augment=False),
                         batch_size=256, shuffle=True, num_workers=2)
    model.train()
    steps = 0
    for x in ld:
        xb = x[0] if isinstance(x, (list, tuple)) else x
        xb = xb.to(ps.DEV)
        logits = model(xb).logits.float()
        prob = torch.softmax(logits, 1)
        conf, pseudo = prob.max(1)
        mask = conf >= 0.90
        if int(mask.sum()) >= 8:
            loss = F.cross_entropy(logits[mask], pseudo[mask])
            ent = -(prob * torch.log(prob.clamp_min(1e-8))).sum(1).mean()
            loss = loss + 0.1 * ent
            opt.zero_grad()
            loss.backward()
            opt.step()
        steps += 1
        if steps >= 200:
            break
    model.eval()
    shot_base = base_prob(model)
    add("shot_base", shot_base)
    # fuse with spectral heads computed on the original model (heads are source-only)
    add("shot+fusion", 0.8 * (0.6 * shot_base + 0.4 * p_ms) + 0.2 * p_s2)

with open(a.out, "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
print("saved", a.out)
