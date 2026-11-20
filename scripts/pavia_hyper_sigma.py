"""Pavia + HyperSIGMA frozen feature head (9x9 window, PCA 20).

Steps: PCA on target aligned image -> 9x9 patches -> frozen HyperSIGMA spec-vit-base
-> features via hook on final linear -> logistic regression on 1260 source labels
-> target posterior -> fuse with base (Gaussian sigma=3).
"""
import sys
sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression

from data import (align_target_bands, budgeted_source_split, coordinates_from_mask,
                  load_source_scene, load_target_ground_truth_only, load_target_image_only)

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
PAV = "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia"
CKPT = "/root/autodl-tmp/v7clean/results_ablation_clean/pavia/pavia_adopted_s1237_seed1237/selected_model.pt"
W = 9
PC = 20

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
t = ck["args"]
if isinstance(t, dict):
    t = argparse.Namespace(**t)
nm = "median" if getattr(t, "amplitude_channel", False) else "l2"
src = load_source_scene(t.data_path, t.source_name, t.num_classes, normalize_mode=nm)
tgt = load_target_image_only(t.data_path, t.target_name, normalize_mode=nm)
aligned, _ = align_target_bands(src.image, tgt.image, strength=t.band_alignment_strength,
                                renormalize=nm != "median")
H, Wd = aligned.shape[:2]
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)

# PCA on target (label-free)
rs = np.random.default_rng(0)
idx = rs.choice(len(coords), size=min(60000, len(coords)), replace=False)
X = aligned[coords[idx, 0], coords[idx, 1]].astype(np.float32)
mu = X.mean(0)
_, _, vt = np.linalg.svd(X - mu, full_matrices=False)
comp = vt[:PC].astype(np.float32)  # [PC, bands]
pad = W // 2
img_pad = np.pad(aligned, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
img_pca = (img_pad.reshape(-1, img_pad.shape[-1]) - mu) @ comp.T
img_pca = img_pca.reshape(img_pad.shape[0], img_pad.shape[1], PC).astype(np.float32)


def make_patches(cs, bs=512):
    out = []
    for i in range(0, len(cs), bs):
        cc = cs[i:i + bs]
        p = np.stack([img_pca[r:r + W, c:c + W] for r, c in cc])
        out.append(torch.from_numpy(p).permute(0, 3, 1, 2))
    return out


sys.path.insert(0, "/root/autodl-tmp/HyperSIGMA_repo/ImageClassification")
from model import ss_fusion_cls  # noqa: E402

hs = ss_fusion_cls.SSFusionFramework(img_size=W, in_channels=PC, patch_size=2,
                                     classes=C + 1, model_size="base").to(DEV)
ckh = torch.load("/root/autodl-tmp/weights/spec-vit-base-ultra-checkpoint-1599.pth",
                 map_location="cpu", weights_only=False)
sd = ckh["model"] if isinstance(ckh, dict) and "model" in ckh else ckh
for k in list(sd.keys()):
    if any(d in k for d in ["patch_embed.proj", "spat_map", "spat_output_maps", "pos_embed"]):
        del sd[k]
own = hs.state_dict()
pref = {}
for k, v in sd.items():
    kk = "spectral_encoder." + k
    if kk in own and own[kk].shape == v.shape:
        pref[kk] = v
hs.load_state_dict(pref, strict=False)
hs.eval()
print("HS weights loaded:", len(pref), flush=True)

last_linear = None
for n, m in hs.named_modules():
    if isinstance(m, torch.nn.Linear):
        last_linear = m
buf = {}
last_linear.register_forward_pre_hook(lambda mod, inp: buf.__setitem__("x", inp[0].detach()))


def extract(cs, bs=256):
    feats = []
    with torch.no_grad():
        for i in range(0, len(cs), bs):
            cc = cs[i:i + bs]
            p = np.stack([img_pca[r:r + W, c:c + W] for r, c in cc])
            x = torch.from_numpy(p).permute(0, 3, 1, 2).to(DEV)
            _ = hs(x)
            feats.append(buf["x"].float().cpu())
    return torch.cat(feats, 0).numpy()


tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=1237 + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
fs = extract(sc)
print("source feats", fs.shape, flush=True)
clf = LogisticRegression(max_iter=800, C=1.0).fit(fs, sl)
print("source train acc", float(clf.score(fs, sl)), flush=True)

# target: batched predict_proba
probs_hs = np.zeros((len(coords), C), dtype=np.float32)
bs = 512
with torch.no_grad():
    for i in range(0, len(coords), bs):
        cc = coords[i:i + bs]
        p = np.stack([img_pca[r:r + W, c:c + W] for r, c in cc])
        x = torch.from_numpy(p).permute(0, 3, 1, 2).to(DEV)
        _ = hs(x)
        probs_hs[i:i + bs] = clf.predict_proba(buf["x"].float().cpu().numpy())
        if i % 51200 == 0:
            print("target", i, "/", len(coords), flush=True)

# base probs from our model
sys.path.insert(0, "/root/autodl-tmp/v7clean")
from model import DualReliabilityEncoder  # noqa: E402
import torch.utils.data as data  # noqa: E402
from data import PatchDataset  # noqa: E402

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

gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0


def rep(name, p):
    pred = p.argmax(1)
    oa = float((pred[msk] == gtl[msk]).mean() * 100)
    rec = [float((pred[msk & (gtl == c)] == c).mean() * 100) for c in range(C)]
    print(f"{name}: OA={oa:.2f} AA={np.mean(rec):.2f} per_class={[round(r,1) for r in rec]}", flush=True)


rep("HyperSIGMA head only", probs_hs)
rep("base (gaussian)", base)
for eta in (0.1, 0.2, 0.3):
    rep(f"base+HS eta={eta}", (1 - eta) * base + eta * probs_hs)
