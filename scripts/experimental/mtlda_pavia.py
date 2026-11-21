"""Independent MTLDA-style UDA baseline (no pretraining, no target pseudo-labels).

Faithful-in-spirit reimplementation of the 2025 dual-domain multi-task UDA recipe:
  * shared CNN encoder + two classifiers
  * source: CE (both heads) + supervised contrastive (SCL)
  * target: two augmented views, feature masking (FMDA), unsupervised contrastive (TCL)
  * adversarial: classifiers maximise prediction discrepancy on target,
    encoder minimises it
Evaluated with the SAME strict protocol as RMDANet (all valid pixels, adaptive
Gaussian sigma=3, GT read only after predictions are frozen).
"""
import argparse
import json
import math
import sys

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from scipy.ndimage import gaussian_filter
from sklearn.metrics import cohen_kappa_score, confusion_matrix

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/core")
from data import (PatchDataset, align_target_bands, budgeted_source_split,
                  coordinates_from_mask, load_source_scene, load_target_image_only,
                  load_target_ground_truth_only, spatially_stratified_subset)  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def supcon(feats, labels, T=0.10):
    f = F.normalize(feats, dim=1)
    sim = f @ f.t() / T
    sim = sim - sim.max(1, keepdim=True).values.detach()
    exp = sim.exp()
    diag = torch.eye(len(f), device=f.device, dtype=torch.bool)
    pos = labels[:, None].eq(labels[None, :]) & (~diag)
    log_prob = sim - exp.sum(1, keepdim=True).log()
    pos_cnt = pos.sum(1).clamp_min(1)
    return -((log_prob * pos).sum(1) / pos_cnt).mean()


def nt_xent(z1, z2, T=0.20):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = (z1 @ z2.t()) / T
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def fmda(f, ratio=0.2):
    if ratio <= 0:
        return f
    mask = (torch.rand_like(f) > ratio).float()
    return f * mask


def aug(x):
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(-1,))
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=(-2,))
    if torch.rand(1).item() < 0.5:
        x = x * (0.9 + 0.2 * torch.rand_like(x))
    return x


class Encoder(nn.Module):
    def __init__(self, bands, dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(bands, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1237)
    ap.add_argument("--spc", type=int, default=180)
    ap.add_argument("--patch", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--smoke-epochs", type=int, default=0)
    ap.add_argument("--no-scl", action="store_true")
    ap.add_argument("--no-tcl", action="store_true")
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument("--data-path", default="/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets/Pavia")
    ap.add_argument("--out", default="/root/autodl-tmp/mtlda.json")
    a = ap.parse_args()
    epochs = a.smoke_epochs or a.epochs

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    src = load_source_scene(a.data_path, "paviaU", 7, normalize_mode="l2")
    tgt = load_target_image_only(a.data_path, "paviaC", normalize_mode="l2")
    aligned, _ = align_target_bands(src.image, tgt.image, strength=0.1, renormalize=True)
    H, W = aligned.shape[:2]
    valid = np.linalg.norm(aligned, axis=-1) > 0
    coords_all = np.argwhere(valid)

    tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                                  samples_per_class=a.spc, train_fraction=1.0)
    sc = coordinates_from_mask(tr > 0)
    sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

    sub = spatially_stratified_subset(coords_all, maximum=30000, seed=a.seed + 17,
                                      grid_size=30, stratified_fraction=0.82)
    tc = coords_all[sub]

    src_ds = PatchDataset(src.image, sc, patch_size=a.patch, labels=sl, augment=False)
    tgt_ds = PatchDataset(aligned, tc, patch_size=a.patch, labels=None, augment=False)
    src_ld = data.DataLoader(src_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=2)
    tgt_ld = data.DataLoader(tgt_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=2)

    enc = Encoder(src.image.shape[-1]).to(DEV)
    c1 = nn.Linear(128, 7).to(DEV)
    c2 = nn.Linear(128, 7).to(DEV)
    opt_src = torch.optim.Adam(list(enc.parameters()) + list(c1.parameters()) + list(c2.parameters()), lr=1e-3, weight_decay=1e-4)
    opt_heads = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=1e-3, weight_decay=1e-4)
    opt_enc = torch.optim.Adam(enc.parameters(), lr=1e-3, weight_decay=1e-4)

    def src_iter():
        while True:
            for x, y in src_ld:
                yield x, y

    def tgt_iter():
        while True:
            for x in tgt_ld:
                yield x[0] if isinstance(x, (list, tuple)) else x

    si, ti = src_iter(), tgt_iter()
    for ep in range(epochs):
        enc.train()
        for _ in range(a.steps):
            xs, ys = next(si)
            xt = next(ti)
            xs, ys, xt = xs.to(DEV), ys.to(DEV), xt.to(DEV)

            # stage 1: source supervision + SCL
            f_s = enc(aug(xs))
            scl_w = 0.0 if a.no_scl else 0.5
            loss_src = (F.cross_entropy(c1(f_s), ys) + F.cross_entropy(c2(f_s), ys)
                        + scl_w * supcon(f_s, ys))
            opt_src.zero_grad(); loss_src.backward(); opt_src.step()

            if a.source_only:
                continue
            # stage 2: heads keep source accuracy while MAXIMISING target discrepancy
            for p in enc.parameters():
                p.requires_grad_(False)
            z_s = enc(xs)
            z1, z2 = enc(aug(xt)), enc(aug(xt))
            dis = (F.softmax(c1(fmda(z1)), 1) - F.softmax(c2(fmda(z2)), 1)).abs().mean()
            loss_h = (F.cross_entropy(c1(z_s), ys) + F.cross_entropy(c2(z_s), ys)
                      - 0.1 * dis)
            opt_heads.zero_grad(); loss_h.backward(); opt_heads.step()
            for p in enc.parameters():
                p.requires_grad_(True)

            # stage 3: encoder keeps source accuracy while MINIMISING discrepancy + TCL
            for p in list(c1.parameters()) + list(c2.parameters()):
                p.requires_grad_(False)
            z_s = enc(xs)
            z1, z2 = enc(aug(xt)), enc(aug(xt))
            dis_e = (F.softmax(c1(fmda(z1)), 1) - F.softmax(c2(fmda(z2)), 1)).abs().mean()
            tcl = nt_xent(z1, z2)
            tcl_w = 0.0 if a.no_tcl else 0.1
            loss_e = (F.cross_entropy(c1(z_s), ys) + F.cross_entropy(c2(z_s), ys)
                      + 0.1 * dis_e + tcl_w * tcl)
            opt_enc.zero_grad(); loss_e.backward(); opt_enc.step()
            for p in list(c1.parameters()) + list(c2.parameters()):
                p.requires_grad_(True)
        if (ep + 1) % 10 == 0 or ep == 0:
            _dis = 0.0 if a.source_only else float(dis_e.detach())
            _tcl = 0.0 if a.source_only else float(tcl.detach())
            print(f"epoch {ep+1}/{epochs} src={float(loss_src.detach()):.3f} dis={_dis:.4f} tcl={_tcl:.4f}", flush=True)

    # ---------------- strict evaluation ----------------
    enc.eval(); c1.eval(); c2.eval()
    gt = load_target_ground_truth_only(a.data_path, "paviaC", 7)
    gtl = gt[coords_all[:, 0], coords_all[:, 1]].astype(np.int64) - 1
    msk = gtl >= 0

    ld = data.DataLoader(PatchDataset(aligned, coords_all, patch_size=a.patch, labels=None, augment=False),
                         batch_size=256, shuffle=False, num_workers=2)
    probs = []
    with torch.no_grad():
        for x in ld:
            xb = (x[0] if isinstance(x, (list, tuple)) else x).to(DEV)
            p = (F.softmax(c1(enc(xb)), 1) + F.softmax(c2(enc(xb)), 1)) / 2.0
            probs.append(p.cpu().numpy())
    prob = np.concatenate(probs, 0)
    grid = np.zeros((H, W, 7), dtype=np.float64)
    grid[coords_all[:, 0], coords_all[:, 1]] = prob
    for ch in range(7):
        grid[:, :, ch] = gaussian_filter(grid[:, :, ch], sigma=3.0)
    p_final = grid[coords_all[:, 0], coords_all[:, 1]]
    pred = p_final.argmax(1)
    oa = float((pred[msk] == gtl[msk]).mean() * 100)
    rec = [float((pred[msk & (gtl == c)] == c).mean() * 100) for c in range(7)]
    aa = float(np.mean(rec))
    kappa = float(cohen_kappa_score(gtl[msk], pred[msk]))
    res = {"seed": a.seed, "spc": a.spc, "patch": a.patch, "epochs": epochs,
           "oa": round(oa, 2), "aa": round(aa, 2), "kappa": round(kappa, 4),
           "per_class": [round(v, 1) for v in rec],
           "target_eval_n": int(msk.sum())}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    torch.save({"enc": enc.state_dict(), "c1": c1.state_dict(), "c2": c2.state_dict()},
               a.out.replace(".json", f"_s{a.seed}.pt"))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
