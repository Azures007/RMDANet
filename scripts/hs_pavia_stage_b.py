"""Stage B: fuse base model probs with HyperSIGMA posterior npz (Pavia)."""
import sys
sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
import torch.utils.data as data
from model import DualReliabilityEncoder
from data import (PatchDataset, align_target_bands, load_source_scene,
                  load_target_ground_truth_only, load_target_image_only)

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
ckpt = "/root/autodl-tmp/v7clean/results_ablation_clean/pavia/pavia_adopted_s1237_seed1237/selected_model.pt"
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
t = ck["args"]
if isinstance(t, dict):
    t = argparse.Namespace(**t)
nm = "median" if getattr(t, "amplitude_channel", False) else "l2"
src = load_source_scene(t.data_path, t.source_name, t.num_classes, normalize_mode=nm)
tgt = load_target_image_only(t.data_path, t.target_name, normalize_mode=nm)
aligned, _ = align_target_bands(src.image, tgt.image, strength=t.band_alignment_strength,
                                renormalize=nm != "median")
C = int(t.num_classes)
H, Wd = aligned.shape[:2]
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0

ha = any(str(k).endswith("_alpha_logit") for k in ck["model"])
m = DualReliabilityEncoder(
    bands=int(getattr(t, "bands", src.image.shape[-1])), num_classes=C,
    projection_dim=t.projection_dim, projection_norm=t.projection_norm,
    aspp_mode=t.aspp_mode, pooling_mode=t.pooling_mode,
    spectral_fusion_mode=t.spectral_fusion_mode, amplitude_channel=t.amplitude_channel,
    use_spectral_branch=True, pool_center_size=getattr(t, "pool_center_size", 5),
    pool_temperature=getattr(t, "pool_temperature", 0.30),
    pool_gate_init=tuple(float(v) for v in str(getattr(t, "pool_gate_init", "0.6,0.3,0.1")).split(",")),
    pool_residual=ha, pool_alpha_logit=getattr(t, "pool_alpha_logit", -4.0),
    fusion_alpha=getattr(t, "fusion_alpha", 1.0), fusion_delta=getattr(t, "fusion_delta", -0.2),
    fusion_tau_a=getattr(t, "fusion_tau_a", 0.20), fusion_t_a=getattr(t, "fusion_t_a", 0.10),
    fusion_t_w=getattr(t, "fusion_t_w", 0.15), fusion_w_min=getattr(t, "fusion_w_min", 0.10),
    fusion_w_max=getattr(t, "fusion_w_max", 0.90)).to(DEV)
m.load_state_dict(ck["model"], strict=True)
m.eval()
ld = data.DataLoader(PatchDataset(aligned, coords, patch_size=t.patch_size, labels=None, augment=False),
                     batch_size=512, shuffle=False)
ps = []
with torch.no_grad():
    for x in ld:
        xb = x[0] if isinstance(x, (list, tuple)) else x
        ps.append(torch.softmax(m(xb.to(DEV)).logits.float(), 1).cpu().numpy())
prob = np.concatenate(ps, 0)
pm = np.zeros((H, Wd, C), dtype=np.float32)
pm[coords[:, 0], coords[:, 1]] = prob.astype(np.float32)
for c in range(C):
    pm[:, :, c] = gaussian_filter(pm[:, :, c], sigma=3.0, mode="nearest")
base = pm[coords[:, 0], coords[:, 1]].astype(np.float64)

d = np.load("/root/autodl-tmp/hs_pavia_probs.npz")
hs = d["probs"].astype(np.float64)


def rep(name, p):
    pred = p.argmax(1)
    oa = float((pred[msk] == gtl[msk]).mean() * 100)
    rec = [float((pred[msk & (gtl == c)] == c).mean() * 100) for c in range(C)]
    print(f"{name}: OA={oa:.2f} AA={np.mean(rec):.2f} per_class={[round(r, typeof) for r, typeof in zip(rec, rec)]}" if False else
          f"{name}: OA={oa:.2f} AA={np.mean(rec):.2f} per_class={[round(r,1) for r in rec]}", flush=True)


rep("HyperSIGMA only", hs)
rep("base gaussian", base)
for eta in (0.05, 0.1, 0.15, 0.2):
    rep(f"base+HS eta={eta}", (1 - eta) * base + eta * hs)
