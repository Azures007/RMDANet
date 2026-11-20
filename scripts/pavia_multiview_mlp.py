"""Pavia A1+A2: multi-view spectral heads (raw / derivative / continuum-removed / neighborhood-mean)
with 5-seed MLP ensemble per view, fused into the base model probability (eta pre-registered).

Run: cd /root/autodl-tmp/v7clean && python scripts/pavia_multiview_mlp.py
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask, load_target_ground_truth_only  # noqa: E402

DEV = ps.DEV
BASE = ps.BASE
SEEDS = [1237, 1239]
ETAS = [0.2, 0.3, 0.4]
MLP_SEEDS = [0, 1, 2, 3, 4]


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def view_raw(feat):
    return feat


def view_deriv(feat):
    d = np.diff(feat, axis=1)
    return l2n(d)


def view_continuum(feat):
    # approximate continuum removal: spectrum divided by its smoothed version
    sm = uniform_filter(feat, size=(1, 15), mode="nearest")
    r = feat / (np.abs(sm) + 1e-6)
    return l2n(r)


def view_neighborhood(img, coords, W):
    # 3x3 mean spectrum via per-band uniform filter, then sample at coords
    H = img.shape[0]
    mean = np.stack([uniform_filter(img[:, :, b], size=3, mode="nearest")
                     for b in range(img.shape[2])], axis=-1)
    flat = mean.reshape(-1, img.shape[-1])[coords[:, 0] * W + coords[:, 1]].astype(np.float32)
    return l2n(flat)


def train_mlp_multi(src_feat, src_lab, tgt_feat, C, seeds=MLP_SEEDS, epochs=250):
    outs = []
    for sd in seeds:
        torch.manual_seed(sd)
        net = torch.nn.Sequential(torch.nn.Linear(src_feat.shape[1], 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, C)).to(DEV)
        X = torch.from_numpy(src_feat).to(DEV)
        y = torch.from_numpy(src_lab).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(net(X), y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = F.softmax(net(torch.from_numpy(tgt_feat).to(DEV)), 1).cpu().numpy()
        outs.append(p)
    return np.mean(outs, axis=0)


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
        src_raw = ps.spectral_features(src.image, sc, src.image.shape[1])
        tgt_raw = ps.spectral_features(aligned, coords, W)

        views = {
            "raw": (src_raw, tgt_raw),
            "deriv": (view_deriv(src_raw), view_deriv(tgt_raw)),
            "continuum": (view_continuum(src_raw), view_continuum(tgt_raw)),
            "neigh": (view_neighborhood(src.image, sc, src.image.shape[1]),
                      view_neighborhood(aligned, coords, W)),
        }
        posteriors = {}
        for name, (sfeat, tfeat) in views.items():
            posteriors[name] = train_mlp_multi(sfeat, sl, tfeat, C)
            oa, aa, _ = ps.metrics(0.7 * base + 0.3 * posteriors[name], gtl, msk, C)
            print(f"seed={seed} view={name:10s} eta=0.3 OA={oa:.2f} AA={aa:.2f}", flush=True)
            rows.append({"seed": seed, "method": f"single_{name}", "oa": round(oa, 2), "aa": round(aa, 2)})

        p_multi = np.mean(list(posteriors.values()), axis=0)
        for eta in ETAS:
            p = (1.0 - eta) * base + eta * p_multi
            oa, aa, rec = ps.metrics(p, gtl, msk, C)
            rows.append({"seed": seed, "method": f"multiview_eta{eta}", "oa": round(oa, 2),
                         "aa": round(aa, 2), "per_class": [round(r, 1) for r in rec]})
            print(f"seed={seed} multiview eta={eta:.1f} OA={oa:.2f} AA={aa:.2f}", flush=True)
        del m
        torch.cuda.empty_cache()

    with open("/root/autodl-tmp/pavia_multiview_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== MULTIVIEW SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:18s} OA mean={sum(v)/len(v):.2f} runs={v}")


if __name__ == "__main__":
    main()
