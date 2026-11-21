"""Round A+B: improved representation experts (mean-spectra based) and label-free selectors."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d, uniform_filter1d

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
base = ps.gaussian_map(torch.softmax(torch.from_numpy(lg), 1).numpy(), coords, H, W,
                       sigma=ps.adaptive_sigma(t))[coords[:, 0], coords[:, 1]]
tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
ms = [mv.train_mlp_multi(mean_spectra(src.image, sc, src.image.shape[1], sz), sl,
                         mean_spectra(aligned, coords, W, sz), C) for sz in (3, 5, 7)]
p_ms = np.mean(ms, 0)
p_s2 = mv.train_mlp_multi(mean_std_spectra(src.image, sc, src.image.shape[1]), sl,
                          mean_std_spectra(aligned, coords, W), C)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
gt_m = gtl[msk]


def oa(p):
    return float((p.argmax(1)[msk] == gt_m).mean() * 100)


def reps(x):
    sm = uniform_filter1d(x, size=3, axis=1, mode="nearest")
    env = maximum_filter1d(sm, size=7, axis=1, mode="nearest")
    return {
        "d1": np.diff(x, axis=1).astype(np.float32),
        "cr": (sm / np.clip(env, 1e-6, None)).astype(np.float32),
        "bs": x[:, ::2].astype(np.float32),
    }


ms5_s = mean_spectra(src.image, sc, src.image.shape[1], 5)
ms5_t = mean_spectra(aligned, coords, W, 5)
rs, rt = reps(ms5_s), reps(ms5_t)
res = {"seed": a.seed, "oa_seq": round(oa(seq), 2), "experts": {}}
seq_prob = seq
ok_seq = seq.argmax(1) == gtl

expert_probs = {}
for name in ("d1", "cr", "bs"):
    mu, sd = rs[name].mean(0, keepdims=True), rs[name].std(0, keepdims=True) + 1e-8
    fs = ((rs[name] - mu) / sd).astype(np.float32)
    ft = ((rt[name] - mu) / sd).astype(np.float32)
    p = mv.train_mlp_multi(fs, sl, ft, C)
    expert_probs[name] = p
    pred = p.argmax(1)
    ok = pred == gtl
    rescue = (~ok_seq) & ok
    damage = ok_seq & (~ok)
    res["experts"][name] = {
        "oa": round(float(ok[msk].mean() * 100), 2),
        "oracle": round(float((ok_seq | ok)[msk].mean() * 100), 2),
        "rescue": round(float(rescue[msk].mean() * 100), 2),
        "damage": round(float(damage[msk].mean() * 100), 2),
        "fusion_eta015": round(oa(0.85 * seq + 0.15 * p), 2),
        "fusion_eta025": round(oa(0.75 * seq + 0.25 * p), 2),
    }
    if name == "cr":
        print("CR_SUB", round(oa((1 - 0.6) * seq + 0.6 * p), 2), round(oa(p), 2), flush=True)

# ---------------- B: label-free selectors ----------------
def conf_entropy(p):
    prob = np.clip(p, 1e-8, 1)
    conf = prob.max(1)
    ent = -(prob * np.log(prob)).sum(1) / np.log(C)
    return conf, ent


base_prob = base
seq_conf, seq_ent = conf_entropy(seq_prob)
base_conf, base_ent = conf_entropy(base_prob)
sel = {}

# S1: base vs seq, trust base where base is clearly more confident
delta = base_conf - seq_conf
for thr in (0.10, 0.15, 0.20):
    p = np.where((delta > thr)[:, None], base_prob, seq_prob)
    sel[f"S1_base_vs_seq_d{thr}"] = round(oa(p), 2)

# S2/S3: per-expert selector
for name, ep in expert_probs.items():
    ec, ee = conf_entropy(ep)
    for thr in (0.10, 0.20):
        p = np.where(((ec - seq_conf) > thr)[:, None], ep, seq_prob)
        sel[f"S2_{name}_d{thr}"] = round(oa(p), 2)
    # disagreement-only selector: use expert only where seq low-conf and expert high-conf
    p = np.where(((seq_conf < 0.60) & (ec > 0.80))[:, None], ep, seq_prob)
    sel[f"S3_{name}_lowhigh"] = round(oa(p), 2)

# best-of-3 experts selector by max confidence, fallback seq
stack = np.stack([expert_probs[n] for n in ("d1", "cr", "bs")])
ecmax = np.stack([conf_entropy(p)[0] for p in stack], 0).max(0)
best_idx = np.stack([conf_entropy(p)[0] for p in stack], 0).argmax(0)
p_best = np.where((ecmax - seq_conf > 0.2)[:, None],
                  stack[best_idx, np.arange(len(seq_prob))], seq_prob)
sel["S4_argmax_expert_conf"] = round(oa(p_best), 2)

res["selectors"] = sel
res["oracle_union"] = round(float((np.stack([seq] + list(expert_probs.values())).max(0).argmax(1)[msk]
                                   == gt_m).mean() * 100), 2) if False else None
# oracle properly: any expert correct
ok_any = ok_seq.copy()
for p in expert_probs.values():
    ok_any |= p.argmax(1) == gtl
res["oracle_union"] = round(float(ok_any[msk].mean() * 100), 2)

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1)[:2500])
