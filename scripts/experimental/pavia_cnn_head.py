"""D1: source-supervised small CNN head on 5x5 patches (Pavia, eval-only fusion)."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/v7clean")
sys.path.insert(0, "/root/autodl-tmp/v7clean/scripts")
import pavia_six_methods as ps  # noqa: E402
import pavia_multiview_mlp as mv  # noqa: E402
from pavia_n1n2 import mean_spectra  # noqa: E402
from data import budgeted_source_split, coordinates_from_mask  # noqa: E402

DEV = ps.DEV
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1237)
ap.add_argument("--spc", type=int, default=180)
ap.add_argument("--window", type=int, default=5)
ap.add_argument("--out", default="/root/autodl-tmp/d1_cnn.jsonl")
a = ap.parse_args()

ck = torch.load(f"{ps.BASE}/pavia_adopted_s{a.seed}_seed{a.seed}/selected_model.pt",
                map_location="cpu", weights_only=False)
m, aligned, t, src = ps.build(ck)
C = int(t.num_classes)
valid = np.linalg.norm(aligned, axis=-1) > 0
coords = np.argwhere(valid)
H, W = aligned.shape[:2]
logits = ps.infer_logits(m, aligned, coords, t.patch_size).numpy()
prob = F.softmax(torch.from_numpy(logits), 1).numpy()
sigma = ps.adaptive_sigma(t)
base = ps.gaussian_map(prob, coords, H, W, sigma=sigma)[coords[:, 0], coords[:, 1]].astype(np.float64)

tr, _ = budgeted_source_split(src.ground_truth, total_budget_ratio=0.38, seed=a.seed + 11,
                              samples_per_class=a.spc, train_fraction=1.0)
sc = coordinates_from_mask(tr > 0)
sl = tr[sc[:, 0], sc[:, 1]].astype(np.int64) - 1

Wn = a.window
pad = Wn // 2


def make_patches(img, cs):
    p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    return p, cs + pad


src_pad, src_cs = make_patches(src.image, sc)
tgt_pad, tgt_cs = make_patches(aligned, coords)


def batch_patches(padded, cs, idx):
    cc = cs[idx]
    out = np.stack([padded[r - pad:r + pad + 1, c - pad:c + pad + 1] for r, c in cc])
    return torch.from_numpy(out).permute(0, 3, 1, 2).float()


class CNN(nn.Module):
    def __init__(self, bands, C):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(bands, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, C),
        )

    def forward(self, x):
        return self.net(x)


torch.manual_seed(0)
net = CNN(src.image.shape[-1], C).to(DEV)
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
y = torch.from_numpy(sl).to(DEV)
EPOCHS, BS = 120, 64
for ep in range(EPOCHS):
    net.train()
    perm = np.random.permutation(len(sc))
    tot = 0.0
    for i in range(0, len(perm), BS):
        idx = perm[i:i + BS]
        xb = batch_patches(src_pad, src_cs, idx).to(DEV)
        yb = y[idx]
        xb = torch.flip(xb, dims=[3]) if np.random.rand() < 0.5 else xb
        opt.zero_grad()
        loss = F.cross_entropy(net(xb), yb, label_smoothing=0.05)
        loss.backward()
        opt.step()
        tot += float(loss) * len(idx)
    if (ep + 1) % 40 == 0:
        print(f"cnn ep{ep+1} loss={tot/len(sc):.4f}", flush=True)
net.eval()

probs_cnn = []
with torch.no_grad():
    for i in range(0, len(coords), 1024):
        idx = np.arange(i, min(i + 1024, len(coords)))
        xb = batch_patches(tgt_pad, tgt_cs, idx).to(DEV)
        probs_cnn.append(torch.softmax(net(xb), 1).cpu().numpy())
p_cnn = np.concatenate(probs_cnn, 0)

from data import load_target_ground_truth_only  # noqa: E402
gt = load_target_ground_truth_only(t.data_path, t.target_name, C)
gtl = gt[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
msk = gtl >= 0


def rep(name, p):
    oa, aa, rec = ps.metrics(p, gtl, msk, C)
    row = {"seed": a.seed, "window": a.window, "method": name,
           "oa": round(oa, 2), "aa": round(aa, 2),
           "per_class": [round(r, 1) for r in rec]}
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


rep("base_sigma", base)
rep("cnn_only", p_cnn)
for eta in (0.2, 0.3, 0.4):
    rep(f"base+cnn_eta{eta}", (1 - eta) * base + eta * p_cnn)

# best-config pipeline comparison: MS -> S2, then optional CNN stage
post = []
for size in (3, 5, 7):
    fs = mean_spectra(src.image, sc, src.image.shape[1], size)
    ft = mean_spectra(aligned, coords, W, size)
    post.append(mv.train_mlp_multi(fs, sl, ft, C))
p_ms = np.mean(post, 0)
s2src = mv.view_neighborhood  # placeholder noqa
from pavia_s2ms import mean_std_spectra  # noqa: E402
s2s = mean_std_spectra(src.image, sc, src.image.shape[1])
s2t = mean_std_spectra(aligned, coords, W)
p_s2 = mv.train_mlp_multi(s2s, sl, s2t, C)
seq = 0.8 * (0.6 * base + 0.4 * p_ms) + 0.2 * p_s2
rep("seq_MS_S2", seq)
for eta in (0.1, 0.2):
    rep(f"seq_MS_S2+cnn_eta{eta}", (1 - eta) * seq + eta * p_cnn)
