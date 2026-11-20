"""Pavia N1+N2: multi-scale neighborhood means (3/5/7) + edge-aware (spectral-similarity
weighted) neighborhood spectra, 5-MLP ensemble per view, eta=0.3 (and 0.4 reference)."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239]
ETAS = [0.3, 0.4]


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mean_spectra(img, coords, W, size):
    H = img.shape[0]
    out = np.empty((len(coords), img.shape[2]), dtype=np.float32)
    tmp = np.empty((H, img.shape[1], img.shape[2]), dtype=np.float32)
    for b in range(img.shape[2]):
        tmp[:, :, b] = uniform_filter(img[:, :, b], size=size, mode="nearest")
    flat = tmp.reshape(-1, img.shape[2])[coords[:, 0] * W + coords[:, 1]]
    return l2n(flat)


def edge_aware_spectra(img, coords, W, pca_dim=10, tau=0.30):
    H, Wd = img.shape[:2]
    flat_all = img.reshape(-1, img.shape[-1]).astype(np.float32)
    fn_all = l2n(flat_all)
    rs = np.random.default_rng(1)
    idx = rs.choice(len(fn_all), size=min(40000, len(fn_all)), replace=False)
    mu = fn_all[idx].mean(0)
    _, _, vt = np.linalg.svd(fn_all[idx] - mu, full_matrices=False)
    comp = vt[:pca_dim]
    pca = np.zeros((H, Wd, pca_dim), dtype=np.float32)
    pca[coords[:, 0], coords[:, 1]] = (fn_all[coords[:, 0] * Wd + coords[:, 1]] - mu) @ comp.T
    full = np.zeros((H, Wd, img.shape[-1]), dtype=np.float32)
    full[coords[:, 0], coords[:, 1]] = fn_all[coords[:, 0] * Wd + coords[:, 1]]
    center_pca = pca.copy()
    acc = np.zeros((H, Wd, img.shape[-1]), dtype=np.float32)
    wsum = np.zeros((H, Wd), dtype=np.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            sp = np.exp(-((dr * dr + dc * dc) / (2 * 1.0 ** 2)))
            sh_pca = np.roll(np.roll(center_pca, dr, axis=0), dc, axis=1)
            d = ((pca - sh_pca) ** 2).sum(-1)
            w = sp * np.exp(-d / (tau * tau))
            acc += w[..., None] * np.roll(np.roll(full, dr, axis=0), dc, axis=1)
            wsum += w
    mean = (full + acc) / (1.0 + wsum)[..., None]
    return l2n(mean[coords[:, 0], coords[:, 1]])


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

        post = {}
        for size in (3, 5, 7):
            s_feat = mean_spectra(src.image, sc, src.image.shape[1], size)
            t_feat = mean_spectra(aligned, coords, W, size)
            post[f"ms{size}"] = mv.train_mlp_multi(s_feat, sl, t_feat, C)

        src_ea = edge_aware_spectra(src.image, sc, src.image.shape[1])
        tgt_ea = edge_aware_spectra(aligned, coords, W)
        post["edge"] = mv.train_mlp_multi(src_ea, sl, tgt_ea, C)

        def add(name, p):
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": name, "oa": round(oa, 2),
                         "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} {name:22s} OA={oa:.2f} AA={aa:.2f}", flush=True)

        for eta in ETAS:
            add(f"ms3_eta{eta}", (1 - eta) * base + eta * post["ms3"])
            p_ms = (post["ms3"] + post["ms5"] + post["ms7"]) / 3.0
            add(f"multiscale_eta{eta}", (1 - eta) * base + eta * p_ms)
            add(f"edge_eta{eta}", (1 - eta) * base + eta * post["edge"])
            p_all = (post["ms3"] + post["ms5"] + post["ms7"] + post["edge"]) / 4.0
            add(f"N1N2_eta{eta}", (1 - eta) * base + eta * p_all)

        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/pavia_n1n2_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== N1+N2 SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:20s} OA mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
