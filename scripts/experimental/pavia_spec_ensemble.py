import os
"""Pavia spectral-head ensemble: SpectralMLP + SpectralAttn + MAE(LR), fused with base.

Eta is pre-registered: 0.1 / 0.2 / 0.3 (no GT-driven selection; report all).
Run: cd /root/autodl-tmp/v7clean && python scripts/pavia_spec_ensemble.py
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_six_ext as ex  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239]
ETAS = [0.1, 0.2, 0.3]


def main():
    rows = []
    for seed in SEEDS:
        ckpt = f"{BASE}/pavia_adopted_s{seed}_seed{seed}/selected_model.pt"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m, aligned, t, src = ps.build(ck)
        C = int(t.num_classes)
        valid = np.linalg.norm(aligned, axis=-1) > 0
        coords = np.argwhere(valid)
        H, W = aligned.shape[:2]
        gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
        gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
        msk = gtl >= 0
        logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
        prob = F.softmax(torch.from_numpy(logits), 1).numpy()
        base = ps.gaussian_map(prob, coords, H, W)[coords[:, 0], coords[:, 1]].astype(np.float64)

        tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=seed + 11,
                                      samples_per_class=180, train_fraction=1.0)
        sc = coordinates_from_mask(tr > 0)
        sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
        src_feat = ps.spectral_features(src.image, sc, src.image.shape[1])
        tgt_feat = ps.spectral_features(aligned, coords, W)

        # head 1: MLP
        mlp = ex.ps.train_mlp(src_feat, sl, C)
        with torch.no_grad():
            p_mlp = F.softmax(mlp(torch.from_numpy(tgt_feat).to(DEV)), 1).cpu().numpy()
        # head 2: attention prototype
        p_attn = ex.spectral_attn_classifier(src_feat, sl, tgt_feat, C)
        # head 3: masked spectral AE + LR
        zs, zt = ex.spectral_mae_features(src_feat, tgt_feat)
        lr = LogisticRegression(max_iter=500).fit(zs, sl)
        p_ae = lr.predict_proba(zt)

        p_spec = (p_mlp + p_attn + p_ae) / 3.0
        for eta in ETAS:
            p = (1.0 - eta) * base + eta * p_spec
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": f"spec_ens_eta{eta}", "oa": round(oa, 2),
                         "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} spec_ens eta={eta:.1f} OA={oa:.2f} AA={aa:.2f}", flush=True)

        # individual references for the same seed
        for name, p in (("MLP_only", 0.8 * base + 0.2 * p_mlp),
                        ("Attn_only", 0.8 * base + 0.2 * p_attn),
                        ("MAE_only", 0.8 * base + 0.2 * p_ae),
                        ("gaussian_s3", base)):
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": name, "oa": round(oa, 2),
                         "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} {name:12s} OA={oa:.2f} AA={aa:.2f}", flush=True)

        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/pavia_spec_ens_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== ENSEMBLE SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:16s} OA mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
