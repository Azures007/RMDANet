"""Stable training wrapper: detect unstable runs and retry with AMP off.

Runs ablate_4rows.py once, inspects the checkpoint's unsupervised diagnostics
(no target GT). If prior_stability < 0.88 (observed on a divergent Pavia seed)
the run is retried with datasets/<ds>/config.yaml amp=false.

Usage (run from repo root):
  python scripts/train_stable.py --dataset pavia --seed 1243 --tag mytag \
      --extra "--abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1"
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run_training(ds: str, seed: int, tag: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-u", "ablate_4rows.py", "--dataset", ds, "--seed", str(seed),
           "--gpu", "0", "--num_workers", "2", "--tag", tag] + extra
    print("[stable] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def diagnostics(ds: str, tag: str, seed: int, wait_seconds: float = 60.0) -> dict:
    import time as _time
    ckpt = ROOT / "results_ablation_clean" / ds / f"{tag}_seed{seed}" / "selected_model.pt"
    deadline = _time.time() + wait_seconds
    while not ckpt.is_file() and _time.time() < deadline:
        _time.sleep(2.0)
    if not ckpt.is_file():
        return {}
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    return payload.get("selection", {}).get("unsupervised_diagnostics", {}) or {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--score-threshold", type=float, default=0.512)
    ap.add_argument("--prior-threshold", type=float, default=0.88)
    args = ap.parse_args()
    extra = args.extra.split() if args.extra.strip() else []

    run_training(args.dataset, args.seed, args.tag, extra)
    diag = diagnostics(args.dataset, args.seed, args.tag)
    print(f"[stable] diagnostics: {json.dumps(diag)}", flush=True)
    unstable = (
        diag.get("prior_stability", 1.0) < args.prior_threshold
        or diag.get("score", 1.0) < args.score_threshold
    )
    if not unstable:
        print(f"[stable] run OK: {args.tag}", flush=True)
        return

    print("[stable] unstable run detected -> retry with AMP off", flush=True)
    cfg = ROOT / "datasets" / args.dataset / "config.yaml"
    backup = cfg.with_suffix(".yaml.stable_bak")
    shutil.copyfile(cfg, backup)
    try:
        text = cfg.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^  amp: .*$", "  amp: false", text)
        cfg.write_text(text, encoding="utf-8")
        retry_tag = f"{args.tag}_ampoff"
        run_training(args.dataset, args.seed, retry_tag, extra)
        diag2 = diagnostics(args.dataset, args.seed, retry_tag)
        print(f"[stable] retry diagnostics: {json.dumps(diag2)}", flush=True)
        print(f"[stable] final tag: {retry_tag}", flush=True)
    finally:
        shutil.copyfile(backup, cfg)
        backup.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
