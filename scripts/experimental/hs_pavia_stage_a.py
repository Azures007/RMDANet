import os
"""Stage A: HyperSIGMA frozen features -> target posterior npz (Pavia). No import of v7clean model."""
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "core"))
import argparse
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from data import (align_target_bands, budgeted_source_split, coordinates_from_mask,
                  load_source_scene, load_target_image_only)

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
W, PC = 9, 20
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
H, Wd = aligned.shape[:2]
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)

rs = np.random.default_rng(0)
idx = rs.choice(len(coords), size=min(60000, len(coords)), replace=False)
X = aligned[coords[idx, 0], coords[idx, 1]].astype(np.float32)
mu = X.mean(0)
_, _, vt = np.linalg.svd(X - mu, full_matrices=False)
comp = vt[:PC].astype(np.float32)
pad = W // 2
img_pad = np.pad(aligned, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
pca_img = (img_pad.reshape(-1, img_pad.shape[-1]) - mu) @ comp.T
pca_img = pca_img.reshape(img_pad.shape[0], img_pad.shape[1], PC).astype(np.float32)
src_pad = np.pad(src.image, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
pca_src = (src_pad.reshape(-1, src_pad.shape[-1]) - mu) @ comp.T
pca_src = pca_src.reshape(src_pad.shape[0], src_pad.shape[1], PC).astype(np.float32)

sys.path.pop(0)  # remove v7clean/core so HS 'model' package wins
sys.path.pop(0)  # remove v7clean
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
    kk = "spec_encoder." + k
    if kk in own and own[kk].shape == v.shape:
        pref[kk] = v
hs.load_state_dict(pref, strict=False)
hs.eval()
print("HS weights:", len(pref), flush=True)
last_linear = None
for n, mm in hs.named_modules():
    if isinstance(mm, torch.nn.Linear):
        last_linear = mm
buf = {}
last_linear.register_forward_pre_hook(lambda _mod, inp: buf.__setitem__("x", inp[0].detach()))


def extract(pca, cs, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(cs), bs):
            cc = cs[i:i + bs]
            p = np.stack([pca[r:r + W, c:c + W] for r, c in cc])
            x = torch.from_numpy(p).permute(0, 3, 1, 2).to(DEV)
            _ = hs(x)
            out.append(buf["x"].float().cpu().numpy())
    return np.concatenate(out, 0)


tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=1237 + 11,
                              samples_per_class=180, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1
fs = extract(pca_src, sc)
clf = LogisticRegression(max_iter=800).fit(fs, sl)
print("src train acc", float(clf.score(fs, sl)), flush=True)

probs = np.zeros((len(coords), C), dtype=np.float32)
bs = 512
with torch.no_grad():
    for i in range(0, len(coords), bs):
        cc = coords[i:i + bs]
        p = np.stack([pca_img[r:r + W, c:c + W] for r, c in cc])
        x = torch.from_numpy(p).permute(0, 3, 1, 2).to(DEV)
        _ = hs(x)
        probs[i:i + bs] = clf.predict_proba(buf["x"].float().cpu().numpy())
        if i % 102400 == 0:
            print("target", i, flush=True)

np.savez("/root/autodl-tmp/hs_pavia_probs.npz", coords=coords.astype(np.int32), probs=probs)
print("saved", probs.shape, flush=True)
