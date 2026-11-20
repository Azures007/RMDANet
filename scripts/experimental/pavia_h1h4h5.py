import os
"""Pavia H1 (per-pixel confidence-gated eta) + H4 (3-seed main ensemble) + H5 (weighted scales).

All eval-only. Seeds 1237/1239/1241, Gaussian sigma=3 base.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239, 1241]


def gauss_base(prob, coords, H, W):
    C = prob.shape[1]
    pm = np.zeros((H, W, C), dtype=np.float32)
    pm[coords[:, 0], coords[:, 1]] = prob.astype(np.float32)
    for c in range(C):
        pm[:, :, c] = gaussian_filter(pm[:, :, c], sigma=3.0, mode="nearest")
    return pm[coords[:, 0], coords[:, 1]].astype(np.float64)


def main():
    bases, specs = [], []   # per-seed base probs and dict of scale posteriors
    ref = None
    for seed in SEEDS:
        ckpt = f"{BASE}/pavia_adopted_s{seed}_seed{seed}/selected_model.pt"
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m, aligned, t, src = ps.build(ck)
        C = int(t.num_classes)
        valid = np.linalg.norm(aligned, axis=-1) > 0
        coords = np.argwhere(valid)
        H, W = aligned.shape[:2]
        if ref is None:
            gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
            gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
            msk = gtl >= 0
            ref = (coords, H, W, gtl, msk, aligned)
        logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
        prob = F.softmax(torch.from_numpy(logits), 1).numpy()
        bases.append(gauss_base(prob, coords, H, W))

        tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=seed + 11,
                                      samples_per_class=180, train_fraction=1.0)
        sc = coordinates_from_mask(tr > 0)
        sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
        d = {}
        for size in (3, 5, 7):
            s_feat = mean_spectra(src.image, sc, src.image.shape[1], size)
            t_feat = mean_spectra(aligned, coords, W, size)
            d[size] = mv.train_mlp_multi(s_feat, sl, t_feat, C)
        specs.append(d)
        print(f"seed {seed} prepared", flush=True)
        del m
        torch.cuda.empty_cache()

    coords, H, W, gtl, msk, _ = ref
    rows = []

    def add(name, p):
        oa, aa, rec = ps.metrics(p, gtl, msk, C)
        rows.append({"method": name, "oa": round(oa, 2), "aa": round(aa, 2),
                     "per_class": [round(r, 1) for r in rec]})
        print(f"{name:28s} OA={oa:.2f} AA={aa:.2f}", flush=True)

    def equal_spec(d):
        return (d[3] + d[5] + d[7]) / 3.0

    def weighted_spec(d):
        return 0.2 * d[3] + 0.4 * d[5] + 0.4 * d[7]

    # per-seed reference (equal, eta .4)
    for i, seed in enumerate(SEEDS):
        add(f"seed{seed}_equal_eta0.4", 0.6 * bases[i] + 0.4 * equal_spec(specs[i]))
        add(f"seed{seed}_weighted_eta0.4", 0.6 * bases[i] + 0.4 * weighted_spec(specs[i]))

    # H1 gated eta on single seed 1237 and averaged over seeds later
    def gated(base, spec):
        Cc = spec.shape[1]
        ent = -(spec * np.log(np.clip(spec, 1e-8, 1))).sum(1) / np.log(Cc)
        conf = np.clip(1.0 - ent, 0.0, 1.0)
        eta = np.clip(0.2 + 0.3 * conf, 0.2, 0.5)
        return (1 - eta)[:, None] * base + eta[:, None] * spec

    for i, seed in enumerate(SEEDS):
        add(f"seed{seed}_H1gated", gated(bases[i], equal_spec(specs[i])))

    # H4: ensemble main + ensemble spectral
    base_ens = np.mean(bases, axis=0)
    spec_ens = np.mean([equal_spec(d) for d in specs], axis=0)
    spec_ens_w = np.mean([weighted_spec(d) for d in specs], axis=0)
    add("H4_ens_equal_eta0.4", 0.6 * base_ens + 0.4 * spec_ens)
    add("H4_ens_weighted_eta0.4", 0.6 * base_ens + 0.4 * spec_ens_w)
    add("H4_ens_H1gated", gated(base_ens, spec_ens_w))

    with open("/root/autodl-tmp/h1h4h5_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    # 3-seed averages for per-seed variants
    agg = {}
    for r in rows:
        key = r["method"].split("_", 1)[1]
        agg.setdefault(key, []).append(r["oa"])
    print("\n=== 3-SEED AVERAGES ===")
    for k, v in agg.items():
        if len(v) == 3:
            print(f"{k:22s} mean={sum(v)/3:.2f} runs={v}")


if __name__ == "__main__":
    main()
