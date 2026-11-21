"""Expert fusion under a larger source budget (spc configurable)."""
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
ap.add_argument("--spc", type=int, default=360)
ap.add_argument("--pct", type=float, default=0.0)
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
                              samples_per_class=a.spc, train_fraction=1.0,
                              per_class_fraction=a.pct)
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


ms5_s = mean_spectra(src.image, sc, src.image.shape[1], 5)
ms5_t = mean_spectra(aligned, coords, W, 5)


def reps(x):
    sm = uniform_filter1d(x, size=3, axis=1, mode="nearest")
    env = maximum_filter1d(sm, size=7, axis=1, mode="nearest")
    return {"d1": np.diff(x, axis=1).astype(np.float32),
            "cr": (sm / np.clip(env, 1e-6, None)).astype(np.float32),
            "bs": x[:, ::2].astype(np.float32)}


rs, rt = reps(ms5_s), reps(ms5_t)
res = {"seed": a.seed, "spc": a.spc, "oa_seq": round(oa(seq), 2), "experts": {},
       "fusion": {}}
ok_seq = seq.argmax(1) == gtl
all_probs = [seq]
for name in ("d1", "cr", "bs"):
    mu, sd = rs[name].mean(0, keepdims=True), rs[name].std(0, keepdims=True) + 1e-8
    p = mv.train_mlp_multi(((rs[name] - mu) / sd).astype(np.float32), sl,
                           ((rt[name] - mu) / sd).astype(np.float32), C)
    all_probs.append(p)
    ok = p.argmax(1) == gtl
    res["experts"][name] = {
        "oa": round(float(ok[msk].mean() * 100), 2),
        "oracle": round(float((ok_seq | ok)[msk].mean() * 100), 2),
        "rescue": round(float(((~ok_seq) & ok)[msk].mean() * 100), 2),
        "damage": round(float((ok_seq & (~ok))[msk].mean() * 100), 2),
    }
    for eta in (0.10, 0.15, 0.20):
        res["fusion"][f"{name}_eta{eta}"] = round(oa((1 - eta) * seq + eta * p), 2)
    # consensus selector: use expert only where 2+ experts agree and differ from seq
    res["fusion"][f"{name}_consensus"] = round(oa(
        np.where(((p.argmax(1) != seq.argmax(1)) & (p.max(1) > 0.8))[:, None], p, seq)), 2)

# class-restricted fusion for Bricks(2)/Meadow(5)/Bare(6) only
mask_cls = np.isin(seq.argmax(1), [2, 5, 6])
p_best = all_probs[0]
for p in all_probs[1:]:
    p_best = np.where(mask_cls[:, None], 0.85 * p_best + 0.15 * p, p_best)
res["fusion"]["class_restricted_all3"] = round(oa(p_best), 2)

ok_any = ok_seq.copy()
for p in all_probs[1:]:
    ok_any |= p.argmax(1) == gtl
res["oracle_union"] = round(float(ok_any[msk].mean() * 100), 2)

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
