"""Pavia-specific: classifier-head-only fine-tuning with target pseudo labels.

Freezes the encoder; updates only model.classifier (CosineClassifier) using
source labeled samples + high-confidence target pseudo labels. No target GT.

Usage:
  python -u scripts/head_finetune.py --checkpoint <pt> --data-path <dir> \
      --output <pt> --confirm-final-eval
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "scripts"))

from data import (  # noqa: E402
    PatchDataset, align_target_bands, coordinates_from_mask,
    load_source_scene, load_target_ground_truth_only, load_target_image_only,
)
from trainer import build_parser  # noqa: E402
from eval_tta_variants import build_model  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-target", type=float, default=0.5)
    p.add_argument("--conf", type=float, default=0.95)
    p.add_argument("--margin", type=float, default=0.10)
    p.add_argument("--cap-per-class", type=int, default=1500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--confirm-final-eval", action="store_true")
    args = p.parse_args()
    if not args.confirm_final_eval:
        raise PermissionError("Explicit --confirm-final-eval required")

    checkpoint = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    ap = build_parser()
    ap.set_defaults(**checkpoint["args"])
    t = ap.parse_args([])
    t.data_path = args.data_path
    t.num_workers = 0
    try:
        t.bands = int(checkpoint["model"]["spectral_encoder.raw_projection.1.weight"].shape[1])
    except Exception:
        pass
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    mode = "median" if t.amplitude_channel else "l2"
    source = load_source_scene(t.data_path, t.source_name, t.num_classes, normalize_mode=mode)
    target = load_target_image_only(t.data_path, t.target_name, normalize_mode=mode)
    aligned, _ = align_target_bands(source.image, target.image,
                                    strength=t.band_alignment_strength,
                                    renormalize=mode != "median")
    model = build_model(checkpoint, t, device)
    for param in model.parameters():
        param.requires_grad = False
    head_params = list(model.classifier.parameters())
    for param in head_params:
        param.requires_grad = True
    print(f"[head] trainable params: {sum(p.numel() for p in head_params)}")

    gt_source = source.ground_truth
    src_coords = np.argwhere(gt_source > 0)
    src_labels = (gt_source[gt_source > 0] - 1).astype(np.int64)
    src_ds = PatchDataset(source.image, src_coords, t.patch_size, src_labels, augment=True)

    gt_target = load_target_ground_truth_only(t.data_path, t.target_name, t.num_classes)
    valid = (gt_target > 0) & (np.linalg.norm(aligned, axis=-1) > 0)
    tgt_coords = coordinates_from_mask(valid)
    probe = PatchDataset(aligned, tgt_coords, t.patch_size, None, augment=False)
    probe_loader = torch.utils.data.DataLoader(probe, batch_size=256, shuffle=False)
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in probe_loader:
            probs.append(torch.softmax(model(batch[0].to(device)).logits.float(), dim=1).cpu())
    probs = torch.cat(probs)
    conf, pred = probs.max(dim=1)
    top2 = torch.topk(probs, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    keep = ((conf >= args.conf) & (margin >= args.margin)).numpy()
    pred_np = pred.numpy()
    rng = np.random.default_rng(1237)
    kept_coords, kept_labels = [], []
    for class_id in range(t.num_classes):
        idx = np.nonzero(keep & (pred_np == class_id))[0]
        if len(idx) > args.cap_per_class:
            idx = rng.choice(idx, size=args.cap_per_class, replace=False)
        kept_coords.append(tgt_coords[idx])
        kept_labels.append(np.full(len(idx), class_id, dtype=np.int64))
    kept_coords = np.concatenate(kept_coords, axis=0)
    kept_labels = np.concatenate(kept_labels, axis=0)
    print(f"[head] pseudo labels: {len(kept_labels)}")
    tgt_ds = PatchDataset(aligned, kept_coords, t.patch_size, kept_labels, augment=True)

    src_loader = torch.utils.data.DataLoader(src_ds, batch_size=args.batch_size, shuffle=True)
    tgt_loader = torch.utils.data.DataLoader(tgt_ds, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=1e-4)
    model.train()
    for param in model.parameters():
        param.requires_grad = False
    for param in head_params:
        param.requires_grad = True
    for epoch in range(args.epochs):
        src_iter, tgt_iter = iter(src_loader), iter(tgt_loader)
        total = 0.0
        for _ in range(args.steps):
            try:
                sx, sy = next(src_iter)
            except StopIteration:
                src_iter = iter(src_loader); sx, sy = next(src_iter)
            try:
                tx, ty = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader); tx, ty = next(tgt_iter)
            loss = F.cross_entropy(model(sx.to(device)).logits, sy.to(device))
            loss = loss + args.lambda_target * F.cross_entropy(model(tx.to(device)).logits, ty.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        print(f"[head] epoch {epoch + 1}/{args.epochs} loss={total / max(1, args.steps):.4f}")

    payload = dict(checkpoint)
    payload["model"] = model.state_dict()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"[head] saved: {out}")


if __name__ == "__main__":
    main()
