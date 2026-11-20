import os
"""Pavia six-method automatic runner (no shutdown).

Run on server after: cd /root/autodl-tmp/v7clean && python scripts/pavia_six_methods.py

Methods (each on Pavia seeds 1237 and 1239):
  1. AdaBN            : recompute BatchNorm stats on unlabeled target patches (eval-only)
  2. SpectralProto    : per-class mean source spectrum nearest-prototype posterior, fused (eta=0.2)
  3. AbundanceNMF     : NMF abundance features + logistic regression on source labels, fused (eta=0.2)
  4. SpectralMLP      : small torch MLP on L2-normalized spectra trained on source labels, fused (eta=0.2)
  5. SpectralAttn     : NOT_IMPLEMENTED (needs architecture change; deferred)
  6. MAEPretrain      : NOT_IMPLEMENTED (needs multi-hour pretraining; deferred)

Baseline in all cases: v8.3 adaptive Gaussian sigma=3 on the same checkpoint.
"""
import argparse
import json
import sys

import numpy as np
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
from data import (align_target_bands, budgeted_source_split, coordinates_from_mask,
                  load_source_scene, load_target_ground_truth_only,
                  load_target_image_only, PatchDataset)  # noqa: E402
from model import DualReliabilityEncoder  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.decomposition import NMF  # noqa: E402
import torch.utils.data as data  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
BASE = os.environ.get(
    "PAVIA_RESULTS_DIR",
    str(Path(__file__).resolve().parents[1] / "results_ablation_clean" / "pavia"),
)
SEEDS = [1237, 1239]


def build(ck):
    t = ck["args"]
    if isinstance(t, dict):
        t = argparse.Namespace(**t)
    nm = "median" if getattr(t, "amplitude_channel", False) else "l2"
    src = load_source_scene(t.data_path, t.source_name, t.num_classes, normalize_mode=nm)
    tgt = load_target_image_only(t.data_path, t.target_name, normalize_mode=nm)
    aligned, _ = align_target_bands(src.image, tgt.image,
                                    strength=t.band_alignment_strength,
                                    renormalize=nm != "median")
    ha = any(str(k).endswith("_alpha_logit") for k in ck["model"])
    has_spectral = any(str(k).startswith(("spectral_encoder.", "spectral_fusion."))
                       for k in ck["model"])
    m = DualReliabilityEncoder(
        bands=int(getattr(t, "bands", src.image.shape[-1])), num_classes=t.num_classes,
        projection_dim=t.projection_dim, projection_norm=t.projection_norm,
        aspp_mode=t.aspp_mode, pooling_mode=t.pooling_mode,
        spectral_fusion_mode=t.spectral_fusion_mode, amplitude_channel=t.amplitude_channel,
        use_spectral_branch=has_spectral, pool_center_size=getattr(t, "pool_center_size", 5),
        pool_temperature=getattr(t, "pool_temperature", 0.30),
        pool_gate_init=tuple(float(v) for v in str(getattr(t, "pool_gate_init", "0.6,0.3,0.1")).split(",")),
        pool_residual=ha, pool_alpha_logit=getattr(t, "pool_alpha_logit", -4.0),
        fusion_alpha=getattr(t, "fusion_alpha", 1.0),
        fusion_delta=getattr(t, "fusion_delta", -0.2),
        fusion_tau_a=getattr(t, "fusion_tau_a", 0.20),
        fusion_t_a=getattr(t, "fusion_t_a", 0.10),
        fusion_t_w=getattr(t, "fusion_t_w", 0.15),
        fusion_w_min=getattr(t, "fusion_w_min", 0.10),
        fusion_w_max=getattr(t, "fusion_w_max", 0.90)).to(DEV)
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    return m, aligned, t, src


def infer_logits(m, img, coords, ps, bs=512):
    tta = os.environ.get("TTA_FLIP", "0").strip() == "1"
    ld = data.DataLoader(PatchDataset(img, coords, patch_size=ps, labels=None, augment=False),
                         batch_size=bs, shuffle=False)
    out = []
    with torch.no_grad():
        for x in ld:
            xb = x[0] if isinstance(x, (list, tuple)) else x
            xb = xb.to(DEV)
            logits = m(xb).logits.float()
            if tta:
                logits = logits + m(torch.flip(xb, dims=(-1,))).logits.float()
                logits = logits + m(torch.flip(xb, dims=(-2,))).logits.float()
                logits = logits + m(torch.flip(xb, dims=(-2, -1))).logits.float()
                logits = logits / 4.0
            out.append(logits.cpu())
    return torch.cat(out)


def adaptive_sigma(t):
    """Same label-free sigma rule as scripts/final_eval_locked.py."""
    try:
        import yaml
        ds = getattr(t, "dataset", "")
        cfg_path = Path(__file__).resolve().parents[1] / "datasets" / str(ds) / "config.yaml"
        gsd = float((yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("gsd_m", 0.0))
        patch = int(getattr(t, "patch_size", 7))
        if gsd > 0:
            return float(max(0.0, min(3.0, round((60.0 - gsd * patch) / 20.0))))
    except Exception:
        pass
    return 0.0


def gaussian_map(prob, coords, H, W, sigma=3.0):
    C = prob.shape[1]
    pm = np.zeros((H, W, C), dtype=np.float32)
    pm[coords[:, 0], coords[:, 1]] = prob.astype(np.float32)
    for c in range(C):
        pm[:, :, c] = gaussian_filter(pm[:, :, c], sigma=sigma, mode="nearest")
    _sum = pm.sum(axis=2, keepdims=True)
    pm = pm / np.clip(_sum, 1e-8, None)
    return pm


def metrics(prob, gtl, msk, C):
    pred = prob.argmax(1)
    oa = float((pred[msk] == gtl[msk]).mean() * 100)
    rec = [float((pred[msk & (gtl == c)] == c).mean() * 100) for c in range(C)]
    return oa, float(np.mean(rec)), rec


def adabn(model, img, coords, ps, bs=256, passes=1):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None
    model.train()
    ld = data.DataLoader(PatchDataset(img, coords, patch_size=ps, labels=None, augment=False),
                         batch_size=bs, shuffle=False)
    with torch.no_grad():
        for _ in range(passes):
            for x in ld:
                xb = x[0] if isinstance(x, (list, tuple)) else x
                _ = model(xb.to(DEV))
    model.eval()
    return model


def spectral_features(img, coords, W):
    flat = img.reshape(-1, img.shape[-1])[coords[:, 0] * W + coords[:, 1]].astype(np.float32)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)


def spectral_prototype_prob(src_feat, src_lab, tgt_feat, C, temp=0.08):
    protos = np.zeros((C, src_feat.shape[1]), dtype=np.float32)
    for c in range(C):
        m = src_lab == c
        if m.sum() > 0:
            v = src_feat[m].mean(0)
            protos[c] = v / (np.linalg.norm(v) + 1e-8)
    sim = tgt_feat @ protos.T
    e = np.exp((sim - sim.max(1, keepdims=True)) / temp)
    return e / e.sum(1, keepdims=True)


def train_mlp(src_feat, src_lab, C, epochs=200):
    X = torch.from_numpy(src_feat)
    y = torch.from_numpy(src_lab)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, C)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(net(X.to(DEV)), y.to(DEV))
        loss.backward()
        opt.step()
    net.eval()
    return net


def run_seed(seed, out_rows):
    ckpt = f"{BASE}/pavia_adopted_s{seed}_seed{seed}/selected_model.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m, aligned, t, src = build(ck)
    C = int(t.num_classes)
    valid = np.linalg.norm(aligned, axis=-1) > 0
    coords = np.argwhere(valid)
    H, W = aligned.shape[:2]
    gt = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
    gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
    msk = gtl >= 0

    logits = infer_logits(m, aligned, coords, t.patch_size).numpy()
    prob = F.softmax(torch.from_numpy(logits), 1).numpy()
    base = gaussian_map(prob, coords, H, W)[coords[:, 0], coords[:, 1]].astype(np.float64)

    def add(name, p):
        oa, aa, rec = metrics(p, gtl, msk, C)
        out_rows.append({"seed": seed, "method": name,
                         "oa": round(oa, 2), "aa": round(aa, 2),
                         "per_class": [round(r, 1) for r in rec]})
        print(f"seed={seed} {name:16s} OA={oa:.2f} AA={aa:.2f}", flush=True)

    add("gaussian_s3", base)

    # 1) AdaBN
    m2 = adabn(m, aligned, coords, t.patch_size)
    lg2 = infer_logits(m2, aligned, coords, t.patch_size).numpy()
    p2 = F.softmax(torch.from_numpy(lg2), 1).numpy()
    add("AdaBN", gaussian_map(p2, coords, H, W)[coords[:, 0], coords[:, 1]].astype(np.float64))

    # source budget coords and spectra
    tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=seed + 11,
                                  samples_per_class=180, train_fraction=1.0)
    sc = coordinates_from_mask(tr > 0)
    sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
    src_feat = spectral_features(src.image, sc, src.image.shape[1])
    tgt_feat = spectral_features(aligned, coords, W)

    # 2) Spectral prototype fusion
    p_proto = spectral_prototype_prob(src_feat, sl, tgt_feat, C)
    add("SpectralProto", 0.8 * base + 0.2 * p_proto)

    # 3) Abundance (NMF) + LR fusion
    _fmin = tgt_feat.min(0)
    _fmax = tgt_feat.max(0)
    _den = _fmax - _fmin
    _den[_den < 1e-8] = 1.0
    src_nmf = (src_feat - _fmin) / _den
    tgt_nmf = (tgt_feat - _fmin) / _den
    src_nmf = src_nmf - src_nmf.min()
    tgt_nmf = tgt_nmf - tgt_nmf.min()
    nmf = NMF(n_components=C, init="nndsvd", max_iter=150, random_state=0)
    nmf.fit(tgt_nmf)
    src_ab = nmf.transform(src_nmf)
    tgt_ab = nmf.transform(tgt_nmf)
    lr = LogisticRegression(max_iter=500, C=1.0).fit(src_ab, sl)
    p_ab = lr.predict_proba(tgt_ab)
    add("AbundanceNMF", 0.8 * base + 0.2 * p_ab)

    # 4) Spectral MLP ensemble
    mlp = train_mlp(src_feat, sl, C)
    with torch.no_grad():
        p_mlp = F.softmax(mlp(torch.from_numpy(tgt_feat).to(DEV)), 1).cpu().numpy()
    add("SpectralMLP", 0.8 * base + 0.2 * p_mlp)

    # 5/6 deferred
    out_rows.append({"seed": seed, "method": "SpectralAttn", "oa": None, "aa": None,
                     "note": "NOT_IMPLEMENTED (architecture change)"})
    out_rows.append({"seed": seed, "method": "MAEPretrain", "oa": None, "aa": None,
                     "note": "NOT_IMPLEMENTED (multi-hour pretraining)"})
    del m, m2
    torch.cuda.empty_cache()


def main():
    rows = []
    for seed in SEEDS:
        try:
            run_seed(seed, rows)
        except Exception as exc:  # keep going, record failure
            rows.append({"seed": seed, "method": "ERROR", "oa": None, "aa": None,
                         "note": repr(exc)})
            print(f"seed={seed} FAILED: {exc!r}", flush=True)
    with open("/root/autodl-tmp/pavia_six_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n=== SUMMARY ===")
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        if r.get("oa") is not None:
            agg[r["method"]].append(r["oa"])
    for k, v in sorted(agg.items()):
        print(f"{k:16s} OA mean={sum(v)/len(v):.2f}  runs={v}")
    print("\nNOT IMPLEMENTED: SpectralAttn, MAEPretrain (see json notes)")
    print("results -> /root/autodl-tmp/pavia_six_results.json")


if __name__ == "__main__":
    main()
