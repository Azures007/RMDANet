"""Frozen-encoder classifier-head adaptation (no target GT, no pretraining).

Pipeline:
  1) extract RMDANet encoder features for source (180/class) and all target pixels;
  2) train a linear head on source features;
  3) self-train the head on confident, class-balanced target pseudo-labels (2 rounds);
  4) evaluate with the strict protocol (full pixels + adaptive Gaussian sigma=3).
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import pavia_six_methods as ps  # noqa: E402
from data import (PatchDataset, budgeted_source_split, coordinates_from_mask,
                  load_target_ground_truth_only)  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--conf", type=float, default=0.90)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
coords = np.argwhere(np.linalg.norm(aligned, axis=-1) > 0)
H, W = aligned.shape[:2]
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0
tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1


def features(img, cs):
    ld = data.DataLoader(PatchDataset(img, cs, patch_size=t.patch_size, labels=None, augment=False),
                         batch_size=512, shuffle=False, num_workers=2)
    out = []
    with torch.no_grad():
        for x in ld:
            xb = (x[0] if isinstance(x, (list, tuple)) else x).to(ps.DEV)
            out.append(m(xb).features.float().cpu().numpy())
    return np.concatenate(out, 0)


f_s = features(src.image, sc)
f_t = features(aligned, coords)
print("features", f_s.shape, f_t.shape, flush=True)

# base model probabilities (for reference / fusion)
lg = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = torch.softmax(torch.from_numpy(lg), 1).numpy()
base = ps.gaussian_map(prob, coords, H, W, sigma=ps.adaptive_sigma(t))[coords[:, 0], coords[:, 1]]


def train_head(X, y, sw=None):
    clf = LogisticRegression(max_iter=3000, C=1.0)
    clf.fit(X, y, sample_weight=sw)
    return clf


def predict(clf, X):
    p = clf.predict_proba(X)
    if p.shape[1] < C:
        full = np.zeros((len(X), C), dtype=np.float64)
        full[:, clf.classes_] = p
        return full
    return p


def metrics(p):
    pred = p.argmax(1)
    oa = float((pred[msk] == gtl[msk]).mean() * 100)
    rec = [float((pred[msk & (gtl == c)] == c).mean() * 100) for c in range(C)]
    return oa, float(np.mean(rec)), rec


head = train_head(f_s, sl)
res = {"seed": a.seed, "rounds": a.rounds}
oa0, aa0, rec0 = metrics(predict(head, f_t))
res["round0"] = {"oa": round(oa0, 2), "aa": round(aa0, 2), "per_class": [round(v, 1) for v in rec0]}
print("round0", res["round0"], flush=True)

X_train, y_train = [f_s], [sl]
for r in range(1, a.rounds + 1):
    p_t = predict(head, f_t)
    conf = p_t.max(1)
    pseudo = p_t.argmax(1)
    # class-balanced cap
    sel = conf >= a.conf
    if sel.sum() < 100:
        sel = conf >= np.quantile(conf, 1 - 0.2)
    idx = np.where(sel)[0]
    counts = np.bincount(pseudo[idx], minlength=C)
    cap = int(np.median(counts[counts > 0]) * 1.5) if counts.max() > 0 else 0
    keep = []
    for c in range(C):
        ic = idx[pseudo[idx] == c]
        if len(ic) > cap:
            ic = ic[np.argsort(-conf[ic])[:cap]]
        keep.append(ic)
    keep = np.concatenate([k for k in keep if len(k)]) if keep else idx
    head = train_head(np.concatenate([f_s, f_t[keep]], 0),
                      np.concatenate([sl, pseudo[keep]], 0))
    oa, aa, rec = metrics(predict(head, f_t))
    res[f"round{r}"] = {"oa": round(oa, 2), "aa": round(aa, 2),
                        "pseudo_n": int(len(keep)), "per_class": [round(v, 1) for v in rec]}
    print(f"round{r}", res[f"round{r}"], flush=True)

# fusion with base model (0.5/0.5)
p_head = predict(head, f_t)
for w in (0.3, 0.5):
    p = (1 - w) * base + w * p_head
    oa, aa, rec = metrics(p)
    res[f"fusion_head_w{w}"] = {"oa": round(oa, 2), "aa": round(aa, 2),
                                "per_class": [round(v, 1) for v in rec]}
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False)[:800])
