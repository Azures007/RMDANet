"""Error-complementarity diagnostic: main model (B) vs spectral expert (S).

Computes A/B/C/D decomposition, rescue/damage rates and oracle upper bounds
(with target GT, analysis only - never used for model selection).
"""
import argparse
import json
import sys

import numpy as np
import torch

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
ms = []
for size in (3, 5, 7):
    ms.append(mv.train_mlp_multi(mean_spectra(src.image, sc, src.image.shape[1], size), sl,
                                 mean_spectra(aligned, coords, W, size), C))
p_ms = np.mean(ms, 0)
p_s2 = mv.train_mlp_multi(mean_std_spectra(src.image, sc, src.image.shape[1]), sl,
                          mean_std_spectra(aligned, coords, W), C)

pred_b = base.argmax(1)
res = {"seed": a.seed, "n": int(msk.sum())}

def analyse(name, sp):
    pred_s = sp.argmax(1)
    okb = pred_b == gtl
    oks = pred_s == gtl
    both_ok = okb & oks
    rescue = (~okb) & oks
    damage = okb & (~oks)
    both_bad = (~okb) & (~oks)
    oa_b = float(okb[msk].mean() * 100)
    oa_s = float(oks[msk].mean() * 100)
    oa_oracle = float((okb | oks)[msk].mean() * 100)
    rec = {
        "expert": name,
        "oa_base": round(oa_b, 2), "oa_expert": round(oa_s, 2),
        "oa_oracle": round(oa_oracle, 2),
        "rescue_rate": round(float(rescue[msk].mean() * 100), 2),
        "damage_rate": round(float(damage[msk].mean() * 100), 2),
        "both_bad_rate": round(float(both_bad[msk].mean() * 100), 2),
        "per_class_oracle": [],
        "per_class_rescue": [],
        "per_class_damage": [],
    }
    for c in range(C):
        sel = msk & (gtl == c)
        if sel.sum() == 0:
            rec["per_class_oracle"].append(None)
            rec["per_class_rescue"].append(None)
            rec["per_class_damage"].append(None)
            continue
        rec["per_class_oracle"].append(round(float((okb | oks)[sel].mean() * 100), 1))
        rec["per_class_rescue"].append(round(float(rescue[sel].mean() * 100), 1))
        rec["per_class_damage"].append(round(float(damage[sel].mean() * 100), 1))
    return rec

res["vs_MS"] = analyse("MS", p_ms)
res["vs_S2"] = analyse("S2", p_s2)
p_seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
res["vs_seq"] = analyse("seq", p_seq)
oa_seq = float((p_seq.argmax(1) == gtl)[msk].mean() * 100)
res["oa_seq_fusion"] = round(oa_seq, 2)
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
