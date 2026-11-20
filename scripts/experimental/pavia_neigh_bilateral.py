import os
"""Pavia: neigh MLP eta=0.3 + bilateral A, 3 seeds (1237/1239/1241)."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239, 1241]
ETA = 0.3


def bilateral_map(pm, img_p, coords, H, W, radius=2, tau=0.18, strength=0.35,
                  gamma=0.25, ss=1.5):
    p = pm.astype(np.float32).copy()
    maxp = p.max(2)
    gate = np.clip((1.0 - maxp) / gamma, 0.0, 1.0)
    acc = np.zeros_like(p)
    wsum = np.zeros((H, W), dtype=np.float32)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            sp = np.exp(-((dr * dr + dc * dc) / (2.0 * ss * ss)))
            sh_img = np.roll(np.roll(img_p, dr, axis=0), dc, axis=1)
            sh_p = np.roll(np.roll(p, dr, axis=0), dc, axis=1)
            d = ((img_p - sh_img) ** 2).sum(-1)
            w = sp * np.exp(-d / (tau * tau))
            acc += w[..., None] * sh_p
            wsum += w
    smooth = (p + strength * acc) / (1.0 + strength * wsum)[..., None]
    out = p.copy()
    m = gate > 0
    out[m] = (1.0 - gate[m])[:, None] * p[m] + gate[m][:, None] * smooth[m]
    out = np.clip(out, 1e-8, None)
    out = out / out.sum(2, keepdims=True)
    return out[coords[:, 0], coords[:, 1]].astype(np.float64)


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
        pm = ps.gaussian_map(prob, coords, H, W)
        base = pm[coords[:, 0], coords[:, 1]].astype(np.float64)

        tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=seed + 11,
                                      samples_per_class=180, train_fraction=1.0)
        sc = coordinates_from_mask(tr > 0)
        sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
        src_neigh = mv.view_neighborhood(src.image, sc, src.image.shape[1])
        tgt_neigh = mv.view_neighborhood(aligned, coords, W)
        p_neigh = mv.train_mlp_multi(src_neigh, sl, tgt_neigh, C)
        p_mlp = (1.0 - ETA) * base + ETA * p_neigh

        flat = aligned.reshape(-1, aligned.shape[-1])[coords[:, 0] * W + coords[:, 1]].astype(np.float32)
        fn = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
        rs = np.random.default_rng(0)
        idx = rs.choice(len(fn), size=min(40000, len(fn)), replace=False)
        mu = fn[idx].mean(0)
        _, _, vt = np.linalg.svd(fn[idx] - mu, full_matrices=False)
        comp = vt[:10]
        img_p = np.zeros((H, W, 10), dtype=np.float32)
        img_p[coords[:, 0], coords[:, 1]] = (fn - mu) @ comp.T

        def add(name, p):
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": name, "oa": round(oa, 2),
                         "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} {name:18s} OA={oa:.2f} AA={aa:.2f}", flush=True)

        add("gaussian_s3", base)
        add("bilateral_A", bilateral_map(pm, img_p, coords, H, W))
        add("neigh_eta03", p_mlp)
        # neigh-refined probability map -> gaussian -> bilateral
        pnm = np.zeros((H, W, C), dtype=np.float32)
        pnm[coords[:, 0], coords[:, 1]] = p_mlp.astype(np.float32)
        from scipy.ndimage import gaussian_filter
        for c in range(C):
            pnm[:, :, c] = gaussian_filter(pnm[:, :, c], sigma=1.5, mode="nearest")
        add("neigh_eta03+bilateralA", bilateral_map(pnm, img_p, coords, H, W))
        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/pavia_neigh_bilateral_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== 3-SEED SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:20s} OA mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
