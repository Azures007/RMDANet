import os
"""Pavia methods 5 (SpectralAttn) and 6 (MAE-style spectral autoencoder) on 2 seeds.

Run: cd /root/autodl-tmp/v7clean && python scripts/pavia_six_ext.py
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239]


def spectral_attn_classifier(src_feat, src_lab, tgt_feat, C, steps=400, lr=2e-2):
    X = torch.from_numpy(src_feat).to(DEV)
    y = torch.from_numpy(src_lab).to(DEV)
    B = X.shape[1]
    W = torch.nn.Parameter(torch.randn(C, B, device=DEV) * 0.02)
    bias = torch.nn.Parameter(torch.zeros(C, device=DEV))
    opt = torch.optim.Adam([W, bias], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = (X[:, None, :] * W[None, :, :]).sum(-1) + bias
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        T = torch.from_numpy(tgt_feat).to(DEV)
        logits = (T[:, None, :] * W[None, :, :]).sum(-1) + bias
        p = F.softmax(logits, 1).cpu().numpy()
    return p


def spectral_mae_features(src_feat, tgt_feat, enc_dim=16, epochs=300):
    B = src_feat.shape[1]
    X = torch.from_numpy(np.concatenate([src_feat, tgt_feat], 0)).to(DEV)
    enc = torch.nn.Sequential(torch.nn.Linear(B, 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, enc_dim), torch.nn.SiLU()).to(DEV)
    dec = torch.nn.Sequential(torch.nn.Linear(enc_dim, 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, B)).to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    n = X.shape[0]
    for _ in range(epochs):
        idx = torch.randint(0, n, (512,), device=DEV)
        xb = X[idx]
        mask = (torch.rand_like(xb) > 0.2).float()
        rec = dec(enc(xb * mask))
        loss = (((rec - xb) ** 2) * (1.0 - mask)).sum() / ((1.0 - mask).sum() + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = enc(X).cpu().numpy()
    return z[: len(src_feat)], z[len(src_feat):]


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

        # 5) Spectral attention prototype classifier
        p_attn = spectral_attn_classifier(src_feat, sl, tgt_feat, C)
        p5 = 0.8 * base + 0.2 * p_attn
        oa, aa, rec = ps.metrics(p5, gtl, msk, C)
        rows.append({"seed": seed, "method": "SpectralAttn", "oa": round(oa, 2),
                     "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
        print(f"seed={seed} SpectralAttn     OA={oa:.2f} AA={aa:.2f}", flush=True)

        # 6) MAE-style spectral autoencoder pretraining on source+target (unlabeled target used)
        zs, zt = spectral_mae_features(src_feat, tgt_feat)
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=500).fit(zs, sl)
        p_ae = lr.predict_proba(zt)
        p6 = 0.8 * base + 0.2 * p_ae
        oa, aa, rec = ps.metrics(p6, gtl, msk, C)
        rows.append({"seed": seed, "method": "MAEPretrain", "oa": round(oa, 2),
                     "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
        print(f"seed={seed} MAEPretrain      OA={oa:.2f} AA={aa:.2f}", flush=True)

        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/pavia_six_ext_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== EXT SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:14s} OA mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
