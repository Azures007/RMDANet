import os
"""Pavia S2 + multiscale-mean fusion, 3 seeds.

Candidates (pre-registered):
  A: 0.6*base + 0.4*(0.5*S2 + 0.5*MS)
  B: 0.6*base + 0.4*(0.6*S2 + 0.4*MS)
  C: sequential: 0.8*(0.6*base+0.4*MS) + 0.2*S2
References: S2 alone (eta .4), MS alone (eta .4).
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239, 1241]


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_std_spectra(img, coords, W, size=3):
    H = img.shape[0]
    C = img.shape[2]
    mean = np.empty((H, img.shape[1], C), dtype=np.float32)
    sq = np.empty_like(mean)
    for b in range(C):
        band = img[:, :, b]
        mean[:, :, b] = uniform_filter(band, size=size, mode="nearest")
        sq[:, :, b] = uniform_filter(band * band, size=size, mode="nearest")
    std = np.sqrt(np.clip(sq - mean * mean, 0.0, None))
    idx = coords[:, 0] * W + coords[:, 1]
    fm = mean.reshape(-1, C)[idx]
    fs = std.reshape(-1, C)[idx]
    ct = img.reshape(-1, C)[idx]
    return np.concatenate([fm, fs, ct - fm], axis=1)


def main():
    rows = []
    ref = None
    for seed in SEEDS:
        ck = torch.load(f"{BASE}/pavia_adopted_s{seed}_seed{seed}/selected_model.pt",
                        map_location="cpu", weights_only=False)
        m, aligned, t, src = ps.build(ck)
        C = int(t.num_classes)
        valid = np.linalg.norm(aligned, axis=-1) > 0
        coords = np.argwhere(valid)
        H, W = aligned.shape[:2]
        if ref is None:
            gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
            gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
            msk = gtl >= 0
            ref = (gtl, msk)
        gtl, msk = ref
        logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
        prob = F.softmax(torch.from_numpy(logits), 1).numpy()
        base = ps.gaussian_map(prob, coords, H, W)[coords[:, 0], coords[:, 1]].astype(np.float64)

        tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=seed + 11,
                                      samples_per_class=180, train_fraction=1.0)
        sc = coordinates_from_mask(tr > 0)
        sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

        s2s = l2n(mean_std_spectra(src.image, sc, src.image.shape[1]))
        s2t = l2n(mean_std_spectra(aligned, coords, W))
        p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)

        post = []
        for size in (3, 5, 7):
            f_s = mean_spectra(src.image, sc, src.image.shape[1], size)
            f_t = mean_spectra(aligned, coords, W, size)
            post.append(mv.train_mlp_multi(f_s, sl, f_t, C))
        p_ms = np.mean(post, axis=0)

        def add(name, p):
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": name, "oa": round(oa, 2), "aa": round(aa, 2),
                         "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} {name:16s} OA={oa:.2f} AA={aa:.2f}", flush=True)

        add("S2_only", 0.6 * base + 0.4 * p_s2)
        add("MS_only", 0.6 * base + 0.4 * p_ms)
        add("A_50_50", 0.6 * base + 0.4 * (0.5 * p_s2 + 0.5 * p_ms))
        add("B_60_40", 0.6 * base + 0.4 * (0.6 * p_s2 + 0.4 * p_ms))
        add("C_sequential", 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2)

        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/s2ms_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== 3-SEED SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:14s} mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
