"""Four alternative spectral-representation experts + rescue/damage/oracle analysis.

Experts (all source-supervised MLP heads, 5-ensemble, CENTER spectra):
  d1     first derivative
  d2     second derivative
  cr     continuum-removed (upper-envelope ratio)
  bs     band subset (every 2nd band)

Compared against the deployed fused expert (seq = 0.8*(0.6*base+0.4*MS)+0.2*S2).
GT is used only for the offline analysis (never for selection).
"""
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


def center(img, cs):
    return img[cs[:, 0], cs[:, 1]].astype(np.float32)


def reps(x):
    """x: [N, B] L2-normalised spectra -> dict of representations."""
    out = {}
    out["d1"] = np.diff(x, axis=1).astype(np.float32)
    out["d2"] = np.diff(x, n=2, axis=1).astype(np.float32)
    sm = uniform_filter1d(x, size=3, axis=1, mode="nearest")
    env = maximum_filter1d(sm, size=7, axis=1, mode="nearest")
    out["cr"] = (sm / np.clip(env, 1e-6, None)).astype(np.float32)
    out["bs"] = x[:, ::2].astype(np.float32)
    return out


xs = center(src.image, sc)
xt = center(aligned, coords)
rs, rt = reps(xs), reps(xt)

res = {"seed": a.seed, "oa_seq": round(float((seq.argmax(1) == gtl)[msk].mean() * 100), 2),
       "experts": {}}
pred_seq = seq.argmax(1)
ok_seq = pred_seq == gtl


def analyse(name, p):
    pred = p.argmax(1)
    ok = pred == gtl
    rescue = (~ok_seq) & ok
    damage = ok_seq & (~ok)
    both_bad = (~ok_seq) & (~ok)
    entry = {
        "oa": round(float(ok[msk].mean() * 100), 2),
        "oracle": round(float((ok_seq | ok)[msk].mean() * 100), 2),
        "rescue": round(float(rescue[msk].mean() * 100), 2),
        "damage": round(float(damage[msk].mean() * 100), 2),
        "both_bad": round(float(both_bad[msk].mean() * 100), 2),
        "per_class_rescue": [],
    }
    for c in range(C):
        sel = msk & (gtl == c)
        entry["per_class_rescue"].append(round(float(rescue[sel].mean() * 100), 1) if sel.sum() else None)
    return entry


for name in ("d1", "d2", "cr", "bs"):
    p = mv.train_mlp_multi(rs[name], sl, rt[name], C)
    res["experts"][name] = analyse(name, p)
    res["experts"][name]["fusion_eta015"] = round(float(
        (((0.85 * seq + 0.15 * p).argmax(1)) == gtl)[msk].mean() * 100), 2)
    res["experts"][name]["fusion_eta025"] = round(float(
        (((0.75 * seq + 0.25 * p).argmax(1)) == gtl)[msk].mean() * 100), 2)
    print(name, res["experts"][name], flush=True)

# oracle of seq vs all four experts combined
allp = np.stack([seq] + [mv.train_mlp_multi(rs[n], sl, rt[n], C) for n in ("d1", "d2", "cr", "bs")])
ok_any = np.zeros(len(gtl), dtype=bool)
for i in range(allp.shape[0]):
    ok_any |= allp[i].argmax(1) == gtl
res["oracle_all5"] = round(float(ok_any[msk].mean() * 100), 2)

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "experts"}, ensure_ascii=False))
