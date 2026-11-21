"""Offline risk-estimation probe for CDEC-UDA style correction.

Source 5-fold OOF experts -> logistic risk models P(rescue) / P(damage) from
label-free features -> apply to target with bounded replacement ratio.
GT on target is used only for final scoring.
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from pavia_s2ms import mean_std_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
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

lg = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
base_t = ps.gaussian_map(torch.softmax(torch.from_numpy(lg), 1).numpy(), coords, H, W,
                         sigma=ps.adaptive_sigma(t))[coords[:, 0], coords[:, 1]]
tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1


def feats_mean(img_s, cs_s, img_t, cs_t, size):
    return (mean_spectra(img_s, cs_s, img_s.shape[1], size),
            mean_spectra(img_t, cs_t, img_t.shape[1], size))


def reps(x):
    sm = uniform_filter1d(x, size=3, axis=1, mode="nearest")
    env = maximum_filter1d(sm, size=7, axis=1, mode="nearest")
    return {"d1": np.diff(x, axis=1).astype(np.float32),
            "cr": (sm / np.clip(env, 1e-6, None)).astype(np.float32),
            "bs": x[:, ::2].astype(np.float32)}


def prob_features(p):
    prob = np.clip(p, 1e-8, 1)
    ent = -(prob * np.log(prob)).sum(1) / np.log(C)
    top2 = np.sort(prob, axis=1)[:, -2:]
    return prob.max(1), ent, top2[:, 1] - top2[:, 0]


ms5_s, ms5_t = feats_mean(src.image, sc, aligned, coords, 5)
rs_s, rs_t = reps(ms5_s), reps(ms5_t)

# ---------- source 5-fold OOF for base proxy (MS) and experts ----------
rng = np.random.default_rng(0)
fold_id = np.zeros(len(sc), dtype=int)
for c in range(C):
    idx = np.where(sl == c)[0]
    rng.shuffle(idx)
    for k, part in enumerate(np.array_split(idx, 5)):
        fold_id[part] = k

s2_s = mean_std_spectra(src.image, sc, src.image.shape[1])
s2_t = mean_std_spectra(aligned, coords, W)
oof_base = np.zeros((len(sc), C), dtype=np.float32)
oof_experts = {"S2": np.zeros((len(sc), C), dtype=np.float32)}
for n in ("d1", "cr", "bs"):
    oof_experts[n] = np.zeros((len(sc), C), dtype=np.float32)

for k in range(5):
    trn = fold_id != k
    te = fold_id == k
    ms_probs = []
    for size in (3, 5, 7):
        fs = mean_spectra(src.image, sc[trn], src.image.shape[1], size)
        ft = mean_spectra(src.image, sc[te], src.image.shape[1], size)
        ms_probs.append(mv.train_mlp_multi(fs, sl[trn], ft, C))
    oof_base[te] = np.mean(ms_probs, 0)
    oof_experts["S2"][te] = mv.train_mlp_multi(s2_s[trn], sl[trn], s2_s[te], C)
    for n in ("d1", "cr", "bs"):
        mu, sd = rs_s[n][trn].mean(0, keepdims=True), rs_s[n][trn].std(0, keepdims=True) + 1e-8
        oof_experts[n][te] = mv.train_mlp_multi(((rs_s[n][trn] - mu) / sd).astype(np.float32),
                                                sl[trn], ((rs_s[n][te] - mu) / sd).astype(np.float32), C)

# ---------- risk models on source OOF ----------
bc, be, bm = prob_features(oof_base)
pred_b = oof_base.argmax(1)
ok_b = pred_b == sl
X_parts, y_res, y_dam = [], [], []
for n, p in oof_experts.items():
    ec, ee, em = prob_features(p)
    agree = (p.argmax(1) == pred_b).astype(np.float32)
    X_parts.append(np.stack([bc, be, bm, ec, ee, em, agree], 1))
    ok_e = p.argmax(1) == sl
    y_res.append(((~ok_b) & ok_e).astype(int))
    y_dam.append((ok_b & (~ok_e)).astype(int))
X = np.concatenate(X_parts, 0).astype(np.float64)
y_res = np.concatenate(y_res)
y_dam = np.concatenate(y_dam)
clf_res = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y_res)
clf_dam = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y_dam)

# ---------- target experts (full source) ----------
tgt_experts = {}
tgt_experts["S2"] = mv.train_mlp_multi(s2_s, sl, s2_t, C)
for n in ("d1", "cr", "bs"):
    mu, sd = rs_s[n].mean(0, keepdims=True), rs_s[n].std(0, keepdims=True) + 1e-8
    tgt_experts[n] = mv.train_mlp_multi(((rs_s[n] - mu) / sd).astype(np.float32), sl,
                                        ((rs_t[n] - mu) / sd).astype(np.float32), C)

bct, bet, bmt = prob_features(base_t)
pred_bt = base_t.argmax(1)
cand_p, cand_u, cand_c = [], [], []
for n, p in tgt_experts.items():
    ec, ee, em = prob_features(p)
    agree = (p.argmax(1) == pred_bt).astype(np.float32)
    Xt = np.stack([bct, bet, bmt, ec, ee, em, agree], 1).astype(np.float64)
    u = clf_res.predict_proba(Xt)[:, 1] - clf_dam.predict_proba(Xt)[:, 1]
    cand_p.append(p)
    cand_u.append(u)
    cand_c.append(ec)
cand_p = np.stack(cand_p)      # [J, N, C]
cand_u = np.stack(cand_u)      # [J, N]
cand_c = np.stack(cand_c)
best_j = cand_u.argmax(0)
best_u = cand_u.max(0)
best_p = cand_p[best_j, np.arange(len(base_t))]

# ---------- bounded correction ----------
gt_m = gtl[msk]
res = {"seed": a.seed, "oa_base": round(float((pred_bt[msk] == gt_m).mean() * 100), 2),
       "risk_auc_source_rescue": None, "settings": {}}

def oa(p):
    return round(float((p.argmax(1)[msk] == gt_m).mean() * 100), 2)

from sklearn.metrics import roc_auc_score  # noqa: E402
res["risk_auc_source_rescue"] = round(float(roc_auc_score(y_res, clf_res.predict_proba(X)[:, 1])), 3)
res["risk_auc_source_damage"] = round(float(roc_auc_score(y_dam, clf_dam.predict_proba(X)[:, 1])), 3)

for tau in (0.10, 0.20, 0.30, 0.40):
    for rho in (0.05, 0.10, 0.20):
        sel = best_u > tau
        if sel.sum() == 0:
            continue
        cap = int(rho * len(sel))
        if cap > 0 and sel.sum() > cap:
            thr = np.sort(best_u[sel])[-cap]
            sel = best_u >= thr
        p = np.where(sel[:, None], best_p, base_t)
        res["settings"][f"tau{tau}_rho{rho}"] = {"oa": oa(p), "selected_pct": round(float(sel.mean() * 100), 2)}

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
