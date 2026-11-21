"""Representation probes: Source Linear / Target Linear Oracle (diagnostic only)."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import pavia_six_methods as ps  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
coords = np.argwhere(np.linalg.norm(aligned, axis=-1) > 0)
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0
tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

f_src = ps.infer_features(m, src.image, sc, t.patch_size) if hasattr(ps, "infer_features") else None
if f_src is None:
    def feats(img, cs):
        import torch.utils.data as data
        ld = data.DataLoader(ps.PatchDataset(img, cs, patch_size=t.patch_size, labels=None, augment=False),
                             batch_size=512, shuffle=False)
        out = []
        with torch.no_grad():
            for x in ld:
                xb = (x[0] if isinstance(x, (list, tuple)) else x).to(ps.DEV)
                out.append(m(xb).features.float().cpu().numpy())
        return np.concatenate(out, 0)
    f_src = feats(src.image, sc)
    f_tgt = feats(aligned, coords)

# Source linear probe (frozen encoder)
clf_s = LogisticRegression(max_iter=3000).fit(f_src, sl)
src_acc = float((clf_s.predict(f_src) == sl).mean() * 100)

# Target linear ORACLE: random 50/50 split of labelled target pixels (diagnostic only)
rng = np.random.default_rng(0)
idx = np.where(msk)[0]
rng.shuffle(idx)
half = len(idx) // 2
tr_idx, te_idx = idx[:half], idx[half:]
clf_t = LogisticRegression(max_iter=3000).fit(f_tgt[tr_idx], gtl[tr_idx])
tgt_oracle = float((clf_t.predict(f_tgt[te_idx]) == gtl[te_idx]).mean() * 100)

res = {"seed": a.seed, "source_linear_train_acc": round(src_acc, 2),
       "target_linear_oracle": round(tgt_oracle, 2)}
json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))
