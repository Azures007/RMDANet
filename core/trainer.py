from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils import data

from data import (
    PatchDataset,
    compute_spectral_pca,
    train_target_autoencoder,
    compute_target_frequency,
    align_target_bands,
    build_neighbor_ids,
    coordinates_from_mask,
    labels_at_coordinates,
    load_source_scene,
    load_target_ground_truth_only,
    load_target_image_only,
    spatially_stratified_subset,
    stratified_source_split,
)
from memory import ReliabilityPrototypeMemory
from model import DualReliabilityEncoder, ModelOutput, set_runtime_domain
from prat import PhaseReliabilityResidualAmplitudeTransfer
from loss_families import family_totals
from v71_controls import (reliability_lmmd, maturity_snapshot, independent_spectral_view,
                          js_agreement)
from credibility import coral_loss_weighted, target_credibility
from open_set import sinkhorn_assignment



def class_conditional_coral(source_features, source_labels, target_features,
                           target_labels, target_mask, num_classes):
    """Scheme 3: class-conditional variance alignment (diagonal, class means removed)."""
    if source_features.size(0) < 2 or target_features.size(0) < 2:
        return source_features.new_tensor(0.0)
    src = source_features.float()
    tgt = target_features.float()
    total = src.new_tensor(0.0)
    used = 0
    for cls in range(int(num_classes)):
        smask = source_labels.eq(cls)
        tmask = target_mask & target_labels.eq(cls)
        if int(smask.sum().item()) < 3 or int(tmask.sum().item()) < 3:
            continue
        sc = src[smask]
        tc = tgt[tmask]
        sc = sc - sc.mean(dim=0, keepdim=True)
        tc = tc - tc.mean(dim=0, keepdim=True)
        vs = sc.pow(2).mean(dim=0)
        vt = tc.pow(2).mean(dim=0)
        total = total + ((vs - vt).pow(2) / (vs + 1e-3)).mean()
        used += 1
    if used == 0:
        return src.new_tensor(0.0)
    return total / float(used)


def supcon_loss(features, labels, temperature=0.1):
    """Supervised contrastive loss on source features (TAPDA-style)."""
    f = F.normalize(features.float(), dim=1)
    n = f.size(0)
    sim = (f @ f.t()) / temperature
    eye = torch.eye(n, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(eye, -1e4)
    pos = labels[:, None].eq(labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos.sum(1).clamp_min(1)
    loss = -(log_prob * pos.float()).sum(1) / pos_cnt
    valid = pos.any(1)
    return loss[valid].mean() if bool(valid.any()) else features.new_tensor(0.0)


def coral_loss(source_features, target_features):
    """Deep CORAL: align second-order statistics."""
    if source_features.size(0) < 2 or target_features.size(0) < 2:
        return source_features.new_tensor(0.0)
    d = source_features.size(1)
    ns = source_features.size(0)
    nt = target_features.size(0)
    src = source_features.float()
    tgt = target_features.float()
    src_c = src - src.mean(dim=0, keepdim=True)
    tgt_c = tgt - tgt.mean(dim=0, keepdim=True)
    src_cov = (src_c.t() @ src_c) / (ns - 1)
    tgt_cov = (tgt_c.t() @ tgt_c) / (nt - 1)
    return ((src_cov - tgt_cov) ** 2).sum() / (4.0 * d * d)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone strict unsupervised dual-reliability hyperspectral domain adaptation"
    )
    parser.add_argument("--data_path", type=str, default="./Datasets/Houston/")
    parser.add_argument("--save_path", type=str, default="./results_standalone_dual_reliability/")
    parser.add_argument("--source_name", type=str, default="Houston13")
    parser.add_argument("--target_name", type=str, default="Houston18")
    parser.add_argument("--num_classes", type=int, default=7, help="Number of classes (excluding background)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1233)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--patch_size", type=int, default=17)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--min_steps_per_epoch", type=int, default=5)
    parser.add_argument("--steps_per_epoch", type=int, default=0,
                        help=">0 forces exactly this many source update batches per epoch")
    parser.add_argument("--eval_batch_size", type=int, default=192)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--projection_norm", choices=["layer", "batch"], default="batch")
    # --- DRSE (Dual-branch Reliability Spectral-spatial Encoder) ---
    # ``--no-use_spectral_branch`` removes the spectral branch + reliability fusion,
    # i.e. it turns DRSE off as a whole (single-branch baseline).
    parser.add_argument("--use_spectral_branch", action=argparse.BooleanOptionalAction, default=True)
    # --- RCGP (Residual Center-Guided Pooling), a sub-module of DRSE's spatial branch ---
    parser.add_argument("--pool_center_size", type=int, default=5)
    parser.add_argument("--pool_temperature", type=float, default=0.30)
    parser.add_argument("--pool_gate_init", type=str, default="0.6,0.3,0.1",
                        help="initial softmax weights: global,center,attended")
    parser.add_argument("--pool_residual", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pool_alpha_logit", type=float, default=-4.0,
                        help="initial logit of the residual scale alpha (sigmoid(-4)=0.018)")
    # --- bidirectional spectral reliability fusion (mode='bidirectional') ---
    parser.add_argument("--fusion_alpha", type=float, default=1.0)
    parser.add_argument("--fusion_delta", type=float, default=-0.2)
    parser.add_argument("--fusion_tau_a", type=float, default=0.20)
    parser.add_argument("--fusion_t_a", type=float, default=0.10)
    parser.add_argument("--fusion_t_w", type=float, default=0.15)
    parser.add_argument("--fusion_w_min", type=float, default=0.10)
    parser.add_argument("--fusion_w_max", type=float, default=0.90)
    parser.add_argument("--use_gt_target_mask", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--target_gt_mix_ratio", type=float, default=0.0)
    parser.add_argument("--lambda_cca", type=float, default=0.0)
    parser.add_argument("--cca_start_epoch", type=int, default=40)
    parser.add_argument("--cca_warm_epochs", type=int, default=0)
    parser.add_argument("--cca_temperature", type=float, default=0.10)
    # In strict mode the ratio is the TOTAL source-label budget, not only train.
    parser.add_argument("--strict_source_budget", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source_budget_train_fraction", type=float, default=0.80)
    parser.add_argument("--alignment_maturity_min_samples", type=int, default=12)
    parser.add_argument("--alignment_maturity_min_classes", type=int, default=2)
    parser.add_argument("--alignment_maturity_min_value", type=float, default=0.15)
    parser.add_argument("--align_maturity_gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lmmd_min_samples", type=int, default=2)
    parser.add_argument("--independent_target_reweight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe_strength", type=float, default=0.025)
    parser.add_argument("--source_train_ratio", type=float, default=0.95)
    parser.add_argument("--source_samples_per_class", type=int, default=0)
    parser.add_argument("--target_train_max_samples", type=int, default=100000)
    parser.add_argument("--target_sampling_grid", type=int, default=30)
    parser.add_argument("--target_sampling_stratified_fraction", type=float, default=0.82)
    parser.add_argument("--neighbor_radius", type=int, default=3)
    parser.add_argument("--max_neighbors", type=int, default=12)
    parser.add_argument("--band_alignment_strength", type=float, default=0.45)

    parser.add_argument("--epochs", type=int, default=280)
    parser.add_argument("--refine_epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--refine_lr", type=float, default=7.5e-5)
    parser.add_argument("--weight_decay", type=float, default=4.0e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--ema_decay", type=float, default=0.996)
    parser.add_argument("--include_target_scale_mi", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_ema_teacher", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--label_smoothing", type=float, default=0.035)
    parser.add_argument("--source_class_weight_power", type=float, default=0.32)
    parser.add_argument("--source_sampler_power", type=float, default=0.30)
    parser.add_argument(
        "--pseudo_balance_flag",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pavia-only: strict pseudo-label class balancing (target side)",
    )
    parser.add_argument(
        "--disable_prat_flag",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Disable PRAT only for PaviaU->PaviaC. "
            "Ignored for Houston and all other dataset pairs."
        ),
    )

    parser.add_argument(
        "--collapse_guard_flag",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable a PaviaU->PaviaC-only running pseudo-class collapse guard. "
            "Ignored for Houston and all other dataset pairs."
        ),
    )
    parser.add_argument(
        "--prototype_align_flag",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable PaviaU->PaviaC-only source-class prototype alignment using "
            "high-confidence target pseudo labels. No effect on other dataset pairs."
        ),
    )

    parser.add_argument("--prat_style_max", type=float, default=0.64)
    parser.add_argument("--prat_warm_epochs", type=int, default=55)
    parser.add_argument("--prat_ema_momentum", type=float, default=0.96)
    parser.add_argument("--prat_low_frequency_ratio", type=float, default=0.34)
    parser.add_argument("--prat_amplitude_temperature", type=float, default=0.80)
    parser.add_argument("--prat_energy_temperature", type=float, default=0.65)
    parser.add_argument("--prat_delta_clip", type=float, default=1.25)
    parser.add_argument("--prat_reference_mad_clip", type=float, default=3.0)
    parser.add_argument("--prat_reference_update_interval", type=int, default=4)

    parser.add_argument("--pseudo_start_epoch", type=int, default=80)
    parser.add_argument("--pseudo_warm_epochs", type=int, default=80)

    parser.add_argument("--pseudo_confidence", type=float, default=0.92)
    parser.add_argument("--pseudo_margin", type=float, default=0.10)
    parser.add_argument("--reliability_threshold", type=float, default=0.55)
    parser.add_argument("--cempa_class_cap", type=int, default=12)
    parser.add_argument("--cempa_num_subprototypes", type=int, default=4)
    parser.add_argument("--cempa_min_age", type=int, default=2)
    parser.add_argument("--cempa_min_streak", type=int, default=2)
    parser.add_argument(
        "--pseudo_min_per_class",
        type=int,
        default=0,
        help="per-class minimum accepted pseudo labels per step (0 = disable)",
    )

    parser.add_argument("--lambda_style_supervision", type=float, default=1.0)
    parser.add_argument("--lambda_spectral_aux", type=float, default=0.060)
    parser.add_argument("--lambda_source_metric", type=float, default=0.055)
    parser.add_argument("--lambda_style_pair", type=float, default=0.080)
    parser.add_argument("--lambda_scale_mi", type=float, default=0.010)
    parser.add_argument("--lambda_pseudo", type=float, default=0.38)
    parser.add_argument("--lambda_soft_consistency", type=float, default=0.12)
    parser.add_argument("--lambda_coral", type=float, default=0.0)
    parser.add_argument("--lambda_lmmd", type=float, default=0.0)
    parser.add_argument("--lmmd_start_epoch", type=int, default=80)
    parser.add_argument("--lmmd_warm_epochs", type=int, default=30)

    parser.add_argument("--target_noise_std", type=float, default=0.004)
    parser.add_argument("--target_scale_std", type=float, default=0.015)
    parser.add_argument("--target_band_drop", type=float, default=0.006)
    parser.add_argument("--target_cutout_probability", type=float, default=0.0)

    parser.add_argument("--eval_interval", type=int, default=10)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--checkpoint_topk", type=int, default=5)
    parser.add_argument(
        "--select_final_epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Literature-aligned protocol: report the final epoch instead of "
             "label-free checkpoint selection (pair with an empty source validation split).",
    )
    parser.add_argument("--checkpoint_average", type=int, default=1)
    parser.add_argument("--final_tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip_final_evaluation", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ablation_id", type=str, default="full")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--diagnostic_target_oa", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--amplitude_channel", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--config", type=str, default="", help="YAML config file path")
    parser.add_argument("--use_early_target_adaptation", action=argparse.BooleanOptionalAction, default=False, help="Memory update from epoch 1 (was hardcoded for Pavia)")
    return parser



ABLATION_DESCRIPTIONS: dict[str, str] = {
    "main_base": "Source-only stable spectral-spatial encoder",
    "main_prat": "Source supervision plus PRAT, without target self-training",
    "main_ema_st": "PRAT plus current-epoch EMA pseudo-label self-training",
    "main_reliability": "PRAT plus cross-epoch unified reliability, without prototypes/guard/spatial",
    "main_cempa": "PRAT plus unified reliability and multi-prototype CEMPA, without guard/spatial",
    "full": "Complete dual-reliability model",
    "prat_off_fulladapt": "Full high-level adaptation without PRAT",
    "prat_fixed": "Fixed low-frequency residual amplitude transfer",
    "prat_phase": "Phase-coherence gated residual transfer",
    "prat_phase_energy": "Phase and energy gated residual transfer",
    "prat_replace": "Hard low-frequency amplitude replacement",
    "rel_no_prob_history": "Full model without probability-history labels",
    "rel_no_time": "Full model without age/streak reliability",
    "rel_no_feature": "Full model without feature-drift reliability",
    "rel_no_view": "Full model without teacher/student/strong-view agreement",
    "rel_no_guard": "Full model without frozen semantic guard",
    "rel_no_proto_veto": "Full model without source-prototype reliability/veto",
    "rel_no_spatial": "Full model without spatial reliability/veto/loss",
    "proto_source_only": "CEMPA with source anchors only",
    "proto_single_fixed": "One target prototype per class, fixed update and fixed anchor weight",
    "proto_multi_unweighted": "Three target subprototypes, unweighted update and fixed anchor weight",
    "proto_multi_weighted": "Three target subprototypes, reliability-weighted update and fixed anchor weight",
    "proto_adaptive": "Three target subprototypes with reliability update and adaptive anchors",
    "proto_full3": "Three target subprototypes with adaptive anchors and hard-negative confusion loss",
    "aspp_single": "Single standard 3x3 context branch",
    "aspp_equal": "Four MicroASPP branches with equal weights",
    "pool_gap": "Global average pooling",
    "pool_center": "Center 3x3 pooling",
    "spectral_off": "Context branch only, without spectral auxiliary fusion",
    "spectral_average": "Fixed average of context and spectral representations",
}


def load_config_into_args(args: argparse.Namespace, config_path: str) -> argparse.Namespace:
    """Load YAML config and override args attributes."""
    import yaml
    from pathlib import Path as _Path
    cfg_path = _Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a dict, got {type(cfg)}")
    for _section_name, section in cfg.items():
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            setattr(args, key, value)
    print(f"[config] loaded {config_path}")
    return args


def apply_ablation_profile(args: argparse.Namespace) -> argparse.Namespace:
    if args.ablation_id not in ABLATION_DESCRIPTIONS:
        available = ", ".join(sorted(ABLATION_DESCRIPTIONS))
        raise ValueError(f"Unknown ablation_id={args.ablation_id!r}. Available: {available}")

    # Complete-model defaults. Profiles below only change the studied mechanism.
    args.use_prat = True
    args.prat_mode = "full"
    args.pseudo_mode = "history"  # off | current | history
    args.use_probability_history = True
    args.use_prototype_veto = False
    args.use_target_prototypes = True
    args.reliability_weighted_prototype_update = True
    args.adaptive_anchor = True
    args.use_spectral_aux = True
    args.aspp_mode = "adaptive"
    args.pooling_mode = "guided"
    args.spectral_fusion_mode = "reliable"
    args.fixed_target_anchor_weight = 0.50

    profile = args.ablation_id
    if profile == "main_base":
        args.use_prat = False
        args.pseudo_mode = "off"
        args.use_prototype_veto = False
        args.use_target_prototypes = False
    elif profile == "main_prat":
        args.pseudo_mode = "off"
        args.use_prototype_veto = False
        args.use_target_prototypes = False
    elif profile == "main_ema_st":
        args.pseudo_mode = "current"
        args.use_prototype_veto = False
        args.use_target_prototypes = False
    elif profile == "main_reliability":
        args.use_prototype_veto = False
        args.use_target_prototypes = False
    elif profile == "main_cempa":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "prat_off_fulladapt":
        args.use_prat = False
    elif profile in {"prat_fixed", "prat_phase", "prat_phase_energy", "prat_replace"}:
        args.prat_mode = profile.removeprefix("prat_")
    elif profile == "rel_no_prob_history":
        args.use_probability_history = False
    elif profile == "rel_no_time":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "rel_no_feature":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "rel_no_view":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "rel_no_guard":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "rel_no_proto_veto":
        args.use_prototype_veto = False
    elif profile == "rel_no_spatial":
        pass  # deprecated profile: only removed no-op switches
    elif profile == "proto_source_only":
        args.use_target_prototypes = False
    elif profile == "proto_single_fixed":
        args.cempa_num_subprototypes = 1
        args.reliability_weighted_prototype_update = False
        args.adaptive_anchor = False
    elif profile == "proto_multi_unweighted":
        args.cempa_num_subprototypes = 3
        args.reliability_weighted_prototype_update = False
        args.adaptive_anchor = False
    elif profile == "proto_multi_weighted":
        args.cempa_num_subprototypes = 3
        args.reliability_weighted_prototype_update = True
        args.adaptive_anchor = False
    elif profile == "proto_adaptive":
        args.cempa_num_subprototypes = 3
        args.reliability_weighted_prototype_update = True
        args.adaptive_anchor = True
    elif profile == "proto_full3":
        args.cempa_num_subprototypes = 3
    elif profile == "aspp_single":
        args.aspp_mode = "single"
    elif profile == "aspp_equal":
        args.aspp_mode = "equal"
    elif profile == "pool_gap":
        args.pooling_mode = "gap"
    elif profile == "pool_center":
        args.pooling_mode = "center"
    elif profile == "spectral_off":
        args.spectral_fusion_mode = "off"
        args.use_spectral_aux = False
    elif profile == "spectral_average":
        args.spectral_fusion_mode = "average"

    if bool(getattr(args, "disable_prat_flag", False)):
        args.use_prat = False

    # Historical switches that never wired into the objective must not be
    # recorded as active: remember what was requested, then neutralise them so
    # run_config.json and the paper stay consistent with the real loss.
    _requested_noop = {
        key: bool(getattr(args, key, False))
        for key in ("use_guard", "use_confusion_loss", "use_time_score",
                    "use_feature_score", "use_spatial_reliability", "use_view_score")
    }
    args.requested_noop_switches = {k: v for k, v in _requested_noop.items() if v}
    for key in ("use_guard", "use_confusion_loss", "use_time_score",
                "use_feature_score", "use_spatial_reliability", "use_view_score"):
        setattr(args, key, False)

    return args


def zero_prat_metadata(source: torch.Tensor) -> dict[str, torch.Tensor]:
    batch = source.size(0)
    zeros = source.new_zeros(batch)
    return {
        "frequency_reliability": source.new_zeros(source.shape),
        "sample_reliability": zeros,
        "sample_transfer": zeros,
        "mean_transfer": source.new_tensor(0.0),
    }

def set_seed(seed: int, deterministic: bool) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def cosine_ramp(epoch: int, start: int, warm_epochs: int) -> float:
    if epoch < start:
        return 0.0
    if warm_epochs <= 0:
        return 1.0
    progress = min(1.0, max(0.0, (epoch - start + 1) / warm_epochs))
    return 0.5 - 0.5 * math.cos(math.pi * progress)


def cosine_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch_index: int,
    total_epochs: int,
    base_lr: float,
    minimum_lr: float = 1.0e-6,
    warmup_epochs: int = 5,
) -> float:
    if epoch_index < warmup_epochs:
        lr = base_lr * float(epoch_index + 1) / max(1, warmup_epochs)
    else:
        progress = (epoch_index - warmup_epochs) / max(1, total_epochs - warmup_epochs - 1)
        lr = minimum_lr + 0.5 * (base_lr - minimum_lr) * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    import os as _os
    if _os.environ.get("AMP_BF16", "0").strip() == "1":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def _run_online_slic_finetune(model, args, device, source_dataset, target_dataset):
    """In-process SLIC pseudo-label refinement + short fine-tune (no checkpoint IO)."""
    import numpy as np
    from data import PatchDataset
    try:
        from skimage.segmentation import slic
    except Exception:
        print("[online-slic] skimage missing; skipped")
        return
    image = target_dataset.image
    radius = getattr(target_dataset, "extra_radius", target_dataset.patch_size // 2)
    coordinates = target_dataset.coordinates
    coords_padded = coordinates + radius
    probe = PatchDataset(image, coordinates, patch_size=args.patch_size, labels=None, augment=False)
    loader = data.DataLoader(probe, batch_size=256, shuffle=False, num_workers=0)
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            probs.append(torch.softmax(model(batch[0].to(device)).logits.float(), dim=1).cpu())
    probs = torch.cat(probs)
    confidence, prediction = probs.max(dim=1)
    bands = image[:, :, :3] if image.shape[2] >= 3 else image
    segments = slic(bands, n_segments=int(getattr(args, "online_slic_segments", 3000)),
                    compactness=10.0, start_label=0, channel_axis=-1)
    seg_ids = segments[coords_padded[:, 0], coords_padded[:, 1]]
    pred_np = prediction.numpy(); conf_np = confidence.numpy()
    majority = {}
    thr = float(getattr(args, "online_slic_conf", 0.80))
    for sid in np.unique(seg_ids):
        sel = (seg_ids == sid) & (conf_np >= thr)
        if sel.sum() == 0:
            continue
        vals, counts = np.unique(pred_np[sel], return_counts=True)
        majority[int(sid)] = int(vals[counts.argmax()])
    refined = np.array([majority.get(int(sid), pred_np[i]) for i, sid in enumerate(seg_ids)], dtype=np.int64)
    print(f"[online-slic] refined labels (changed {float((refined != pred_np).mean()):.3f})")
    target_ds = PatchDataset(image, coordinates, patch_size=args.patch_size, labels=refined, augment=True)
    bs = int(getattr(args, "batch_size", 32))
    steps = int(getattr(args, "online_slic_steps", 150))
    epochs = int(getattr(args, "online_slic_epochs", 6))
    lr = float(getattr(args, "online_slic_lr", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-4)
    src_loader = data.DataLoader(source_dataset, batch_size=bs, shuffle=True, num_workers=0)
    tgt_loader = data.DataLoader(target_ds, batch_size=bs, shuffle=True, num_workers=0)
    model.train()
    for epoch in range(epochs):
        src_iter, tgt_iter = iter(src_loader), iter(tgt_loader)
        total = 0.0
        for _ in range(steps):
            try:
                sx, sy = next(src_iter)
            except StopIteration:
                src_iter = iter(src_loader); sx, sy = next(src_iter)
            try:
                tx, ty = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader); tx, ty = next(tgt_iter)
            loss = F.cross_entropy(model(sx.to(device)).logits, sy.to(device))
            loss = loss + 0.5 * F.cross_entropy(model(tx.to(device)).logits, ty.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach())
        print(f"[online-slic] epoch {epoch + 1}/{epochs} loss={total / max(1, steps):.4f}")


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def update_ema(student: nn.Module, teacher: nn.Module, decay: float) -> None:
    with torch.no_grad():
        student_state = dict(student.named_parameters())
        for name, teacher_parameter in teacher.named_parameters():
            teacher_parameter.data.mul_(decay).add_(student_state[name].data, alpha=1.0 - decay)
        student_buffers = dict(student.named_buffers())
        for name, teacher_buffer in teacher.named_buffers():
            source = student_buffers[name]
            if teacher_buffer.dtype.is_floating_point:
                teacher_buffer.data.mul_(decay).add_(source.data, alpha=1.0 - decay)
            else:
                teacher_buffer.data.copy_(source.data)


def strong_target_augmentation(x: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    augmented = x.clone()
    batch, bands, height, width = augmented.shape
    horizontal = torch.rand(batch, device=x.device) < 0.5
    vertical = torch.rand(batch, device=x.device) < 0.5
    if horizontal.any():
        augmented[horizontal] = torch.flip(augmented[horizontal], dims=(-1,))
    if vertical.any():
        augmented[vertical] = torch.flip(augmented[vertical], dims=(-2,))

    scale = 1.0 + float(args.target_scale_std) * torch.randn(
        batch, bands, 1, 1, device=x.device
    )
    scale = scale.view(batch, 1, bands)
    scale = F.avg_pool1d(scale, kernel_size=5, stride=1, padding=2, count_include_pad=os.environ.get("TGT_SCALE_PAD_FIX", "0").strip() != "1")
    scale = scale.view(batch, bands, 1, 1)
    augmented = augmented * scale
    augmented = augmented + float(args.target_noise_std) * torch.randn_like(augmented)

    drop_probability = float(args.target_band_drop)
    if drop_probability > 0:
        drop_mask = torch.rand(batch, bands, 1, 1, device=x.device) < drop_probability
        # Preserve at least one band for every sample.
        all_dropped = drop_mask.flatten(1).all(dim=1)
        if all_dropped.any():
            drop_mask[all_dropped, bands // 2] = False
        augmented = augmented.masked_fill(drop_mask, 0.0)

    if float(args.target_cutout_probability) > 0 and height >= 9 and width >= 9:
        size = max(3, min(height, width) // 5)
        flags = np.random.random(batch) < float(args.target_cutout_probability)
        rows = np.random.randint(0, max(1, height - size + 1), size=batch)
        cols = np.random.randint(0, max(1, width - size + 1), size=batch)
        center = height // 2
        for index in np.nonzero(flags)[0].tolist():
            row = int(rows[index])
            col = int(cols[index])
            # Do not erase the center label location.
            if row <= center < row + size and col <= center < col + size:
                row = 0
                col = 0
            augmented[index, :, row : row + size, col : col + size] = 0.0
    return augmented


def scale_mutual_information_loss(scale_weights: torch.Tensor) -> torch.Tensor:
    weights = scale_weights.float().clamp_min(1e-8)
    sample_entropy = -(weights * weights.log()).sum(dim=1).mean()
    mean_weights = weights.mean(dim=0)
    batch_entropy = -(mean_weights * mean_weights.log()).sum()
    return sample_entropy - batch_entropy


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.detach().float().clamp_min(1e-6)
    return torch.sum(values.float() * weights) / weights.sum().clamp_min(1e-6)


def style_pair_loss(
    source: ModelOutput,
    styled: ModelOutput,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Composite style-consistency loss (SKL + feature + scale + centre)."""
    source_probability = F.softmax(source.logits.float(), dim=1).clamp_min(1e-8)
    styled_probability = F.softmax(styled.logits.float(), dim=1).clamp_min(1e-8)
    symmetric_kl = 0.5 * (
        torch.sum(source_probability * (source_probability.log() - styled_probability.log()), dim=1)
        + torch.sum(styled_probability * (styled_probability.log() - source_probability.log()), dim=1)
    )
    feature_distance = 1.0 - torch.sum(source.features.float() * styled.features.float(), dim=1)
    scale_distance = torch.mean(
        (source.scale_weights.float() - styled.scale_weights.float()).pow(2), dim=1
    )
    center_distance = torch.mean(
        (source.center_weights.float() - styled.center_weights.float()).pow(2), dim=1
    )
    total = weighted_mean(
        symmetric_kl + 0.60 * feature_distance + 0.25 * scale_distance + 0.15 * center_distance,
        sample_weights,
    )
    return total, {
        "style_kl": weighted_mean(symmetric_kl, sample_weights),
        "style_feature": weighted_mean(feature_distance, sample_weights),
        "style_scale": weighted_mean(scale_distance, sample_weights),
        "style_center": weighted_mean(center_distance, sample_weights),
    }


def teacher_consistency_losses(
    strong_output: ModelOutput,
    teacher_output: ModelOutput,
    reliability: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Reliability-weighted soft distillation from the EMA teacher."""
    teacher_probability = F.softmax(teacher_output.logits.detach().float(), dim=1).clamp_min(1e-8)
    log_student = F.log_softmax(strong_output.logits.float(), dim=1)
    soft_ce = -(teacher_probability * log_student).sum(dim=1)
    weights = reliability.detach().pow(2).clamp_min(1e-5)
    return {"soft": weighted_mean(soft_ce, weights)}


def source_metric_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    valid: torch.Tensor,
    margin: float = 0.10,
) -> torch.Tensor:
    valid_samples = valid[labels]
    if not valid_samples.any():
        return features.new_tensor(0.0)
    features = F.normalize(features[valid_samples].float(), dim=1)
    labels = labels[valid_samples]
    normalized_prototypes = F.normalize(prototypes.detach().float(), dim=1)
    similarities = features @ normalized_prototypes.t()
    positive = similarities.gather(1, labels[:, None]).squeeze(1)
    negatives = similarities.clone()
    negatives[:, ~valid] = -1e4
    negatives.scatter_(1, labels[:, None], -1e4)
    hard_negative = negatives.max(dim=1).values
    return F.softplus(hard_negative - positive + margin).mean()


def state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def weighted_average_state_dicts(
    records: list[dict[str, Any]],
    maximum: int,
) -> dict[str, torch.Tensor]:
    selected = sorted(records, key=lambda item: item["score"], reverse=True)[: max(1, maximum)]
    scores = torch.tensor([record["score"] for record in selected], dtype=torch.float64)
    weights = torch.softmax((scores - scores.max()) / 0.25, dim=0)
    averaged: dict[str, torch.Tensor] = {}
    reference = selected[0]["state"]
    for name, tensor in reference.items():
        if tensor.dtype.is_floating_point:
            accumulator = torch.zeros_like(tensor, dtype=torch.float64)
            for weight, record in zip(weights, selected):
                accumulator.add_(record["state"][name].to(torch.float64), alpha=float(weight.item()))
            averaged[name] = accumulator.to(tensor.dtype)
        else:
            averaged[name] = tensor.clone()
    return averaged


def confusion_matrix_numpy(target: np.ndarray, prediction: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted_label in zip(target.tolist(), prediction.tolist()):
        if 0 <= true_label < num_classes and 0 <= predicted_label < num_classes:
            matrix[true_label, predicted_label] += 1
    return matrix


def classification_metrics(matrix: np.ndarray) -> dict[str, Any]:
    total = int(matrix.sum())
    correct = int(np.trace(matrix))
    oa = 100.0 * correct / max(1, total)
    row_sum = matrix.sum(axis=1)
    class_accuracy = np.divide(
        np.diag(matrix), row_sum, out=np.zeros_like(row_sum, dtype=np.float64), where=row_sum > 0
    )
    aa = 100.0 * float(class_accuracy.mean())
    col_sum = matrix.sum(axis=0)
    expected = float(np.dot(row_sum, col_sum)) / max(1.0, float(total * total))
    observed = float(correct) / max(1.0, float(total))
    kappa = (observed - expected) / max(1e-12, 1.0 - expected)
    return {
        "OA": oa,
        "AA": aa,
        "Kappa": kappa,
        "class_accuracy": (100.0 * class_accuracy).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


@torch.no_grad()
def target_consistency_score(
    model: nn.Module,
    target_fit_loader: data.DataLoader,
    device: torch.device,
) -> float:
    """无标签目标域多视图预测一致性。

    对每个目标样本，取原始、水平翻转、垂直翻转三种视图，
    统计三个视图 argmax 一致的比例。不读 GT，不用作训练信号。
    """
    model.eval()
    total_consistent = 0
    total_samples = 0
    for x, _ in target_fit_loader:
        x = x.to(device, non_blocking=True)
        p1 = F.softmax(model(x).logits.float(), dim=1).argmax(dim=1)
        p2 = F.softmax(model(torch.flip(x, dims=(-1,))).logits.float(), dim=1).argmax(dim=1)
        p3 = F.softmax(model(torch.flip(x, dims=(-2,))).logits.float(), dim=1).argmax(dim=1)
        consistent = p1.eq(p2) & p1.eq(p3)
        total_consistent += int(consistent.sum().item())
        total_samples += int(x.size(0))
    return total_consistent / max(1, total_samples)


def label_free_selection_score(
    source_accuracy: float,
    diagnostics: dict[str, float],
    selected_fraction: float,
    target_consistency: float = 0.0,
) -> float:
    """Non-monotonic checkpoint score that does not reward memory age itself."""
    reliability = min(float(diagnostics["reliability"]), 0.62)
    entropy = float(diagnostics["entropy"])
    entropy_quality = math.exp(-((entropy - 0.30) / 0.18) ** 2)
    selected_quality = math.exp(-((float(selected_fraction) - 0.34) / 0.24) ** 2)
    over_selection = max(0.0, float(selected_fraction) - 0.62)
    source_penalty = 1.0 * max(0.0, 98.0 - float(source_accuracy))
    return (
        float(source_accuracy)
        + 7.0 * reliability
        + 2.5 * float(diagnostics["coverage"])
        + 2.5 * float(diagnostics["prototype_coverage"])
        + 2.0 * float(diagnostics["prior_stability"])
        + 2.0 * entropy_quality
        + 3.0 * selected_quality
        + 6.0 * float(target_consistency)
        - 12.0 * over_selection
        - source_penalty
    )


def reliable_output_probability(output: ModelOutput) -> torch.Tensor:
    """Conservative posterior fusion for training and inference.

    The main classifier remains dominant.  Auxiliary context and center-spectrum
    heads can only contribute when their top class agrees with the main head;
    disagreement therefore cannot sharpen an incorrect pseudo label.
    """
    main = F.softmax(output.logits.float(), dim=1).clamp_min(1e-8)
    context = F.softmax(output.context_logits.float(), dim=1).clamp_min(1e-8)
    main_label = main.argmax(dim=1)
    context_agreement = main_label.eq(context.argmax(dim=1)).float()
    context_weight = 0.12 * context_agreement
    if output.spectral_logits is None:
        # DRSE disabled (single-branch): no spectral head to fuse.
        probability = (
            (1.0 - context_weight[:, None]) * main
            + context_weight[:, None] * context
        )
        return probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-8)
    spectral = F.softmax(output.spectral_logits.float(), dim=1).clamp_min(1e-8)
    spectral_agreement = main_label.eq(spectral.argmax(dim=1)).float()
    spectral_weight = (
        0.035
        * context_agreement
        * spectral_agreement
        * output.spectral_reliability.detach().float().clamp(0.0, 1.0)
    )
    probability = (
        (1.0 - context_weight[:, None] - spectral_weight[:, None]) * main
        + context_weight[:, None] * context
        + spectral_weight[:, None] * spectral
    )
    return probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-8)



@torch.no_grad()
def predict_probabilities(model: nn.Module, x: torch.Tensor, use_tta: bool) -> torch.Tensor:
    if not use_tta:
        return reliable_output_probability(model(x))
    views = (x, torch.flip(x, (-1,)), torch.flip(x, (-2,)), torch.flip(x, (-2, -1)))
    probabilities = [reliable_output_probability(model(view)) for view in views]
    probability = torch.stack(probabilities, dim=0).mean(dim=0)
    return probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def evaluate_source(model: nn.Module, loader: data.DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, labels in loader:
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        prediction = predict_probabilities(model, x, use_tta=False).argmax(dim=1)
        correct += int(prediction.eq(labels).sum().item())
        total += int(labels.numel())
    return 100.0 * correct / max(1, total)


@torch.no_grad()
def evaluate_target(
    model: nn.Module,
    loader: data.DataLoader,
    device: torch.device,
    num_classes: int,
    use_tta: bool,
) -> dict[str, Any]:
    model.eval()
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for x, labels in loader:
        x = x.to(device, non_blocking=True)
        probabilities = predict_probabilities(model, x, use_tta=use_tta)
        predictions.append(probabilities.argmax(dim=1).cpu().numpy())
        targets.append(labels.numpy())
    target = np.concatenate(targets) if targets else np.empty(0, dtype=np.int64)
    prediction = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.int64)
    matrix = confusion_matrix_numpy(target, prediction, num_classes)
    return classification_metrics(matrix)


def build_loaders(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    _gate_env = os.environ.get("ALIGN_MATURITY_GATE", "").strip()
    if _gate_env in ("0", "1"):
        args.align_maturity_gate = (_gate_env == "1")
        print(f"[1.5] align_maturity_gate override -> {args.align_maturity_gate}")
    normalize_mode = getattr(args, "_normalize_mode_override", "") or (
        "median" if getattr(args, "amplitude_channel", False) else "l2"
    )
    source_scene = load_source_scene(
        args.data_path, args.source_name, args.num_classes, normalize_mode=normalize_mode
    )
    target_scene = load_target_image_only(
        args.data_path, args.target_name, normalize_mode=normalize_mode
    )
    if source_scene.image.shape[-1] != target_scene.image.shape[-1]:
        raise ValueError("Source and target scenes have different band counts.")
    target_image, alignment = align_target_bands(
        source_scene.image,
        target_scene.image,
        strength=args.band_alignment_strength,
        renormalize=normalize_mode != "median",
    )

    if getattr(args, "strict_source_budget", True):
        from data import budgeted_source_split
        source_train_gt, source_validation_gt = budgeted_source_split(
            source_scene.ground_truth,
            total_budget_ratio=float(args.source_train_ratio),
            seed=args.seed + 11,
            samples_per_class=int(getattr(args, "source_samples_per_class", 0)),
            train_fraction=float(args.source_budget_train_fraction),
            per_class_fraction=float(os.environ.get("SOURCE_PCT", "0") or 0),
        )
        eligible = int((source_train_gt > 0).sum() + (source_validation_gt > 0).sum())
        print(f"[v7.1 source-budget] accessible GT={eligible} "
              f"train={(source_train_gt > 0).sum()} val={(source_validation_gt > 0).sum()} "
              "(all other source labels excluded from training and selection)")
    else:
        source_train_gt, source_validation_gt = stratified_source_split(
            source_scene.ground_truth,
            train_ratio=args.source_train_ratio,
            seed=args.seed + 11,
            samples_per_class=int(getattr(args, "source_samples_per_class", 0)),
        )
    if os.environ.get("SOURCE_CLEAN", "0").strip() == "1":
        try:
            import numpy as _np
            from sklearn.neighbors import NearestNeighbors as _NN
            _coords = _np.argwhere(source_train_gt > 0)
            _labels = source_train_gt[_coords[:, 0], _coords[:, 1]].astype(int)
            _X = source_scene.image[_coords[:, 0], _coords[:, 1]]
            _nn = _NN(n_neighbors=min(6, len(_X))).fit(_X)
            _dist, _idx = _nn.kneighbors(_X)
            _major = []
            for _row in _idx[:, 1:]:
                _vals, _cnts = _np.unique(_labels[_row], return_counts=True)
                _major.append(int(_vals[_cnts.argmax()]))
            _major = _np.asarray(_major)
            _bad = _np.where(_major != _labels)[0]
            _mask = source_train_gt.copy()
            for _i in _bad:
                _mask[_coords[_i, 0], _coords[_i, 1]] = 0
            source_train_gt = _mask
            print(f"[SOURCE_CLEAN] dropped {len(_bad)}/{len(_labels)} source training samples")
        except Exception as _exc:
            print(f"[SOURCE_CLEAN] skipped: {_exc}")
    source_train_coordinates = coordinates_from_mask(source_train_gt > 0)
    source_validation_coordinates = coordinates_from_mask(source_validation_gt > 0)
    source_train_labels = labels_at_coordinates(source_train_gt, source_train_coordinates) - 1
    source_validation_labels = labels_at_coordinates(
        source_validation_gt, source_validation_coordinates
    ) - 1
    # P6: dataset-level low-frequency augmentation enabled via config (Pavia only).
    p6_boost = float(getattr(args, "p6_boost", 0.0) or 0.0)
    if p6_boost > 0.0 and not os.environ.get("P6_BOOST"):
        os.environ["P6_BOOST"] = str(p6_boost)
        os.environ.setdefault("P6_CLASSES", str(getattr(args, "p6_classes", "")))
        os.environ.setdefault("P6_PROB", str(getattr(args, "p6_prob", "0.4")))
        os.environ.setdefault("P6_LOWK", str(getattr(args, "p6_lowk", "3")))
        print(f"[p6] low-frequency boost enabled: {os.environ['P6_BOOST']} "
              f"classes={os.environ.get('P6_CLASSES')}")
    # num_classes is the number of valid classes after subtracting background (0)
    # Labels are 1-N in ground truth, 0-(N-1) after -1, so max of ground truth gives N
    num_classes = int(source_scene.ground_truth.max())
    bands = int(source_scene.image.shape[-1])
    if os.environ.get("FREQ_DUAL", "").strip() == "1":
        bands *= 2
    args.bands = int(bands)

    if os.environ.get("SPECTRAL_PCA", "").strip() not in ("", "0"):
        compute_spectral_pca(
            target_image, int(os.environ.get("SPECTRAL_PCA", "30")), seed=int(args.seed))
    if os.environ.get("PRETRAIN_FE", "").strip() == "1":
        latent_dim = train_target_autoencoder(
            target_image, int(os.environ.get("PRETRAIN_FE_LATENT", "32")),
            seed=int(args.seed))
        bands += latent_dim
        args.bands = int(bands)
    if os.environ.get("FFT_AUG", "").strip() == "1":
        compute_target_frequency(
            target_image, int(args.patch_size), seed=int(args.seed))
    target_mask_full = np.linalg.norm(target_image, axis=-1) > 0
    if getattr(args, "use_gt_target_mask", False) or float(getattr(args, "target_gt_mix_ratio", 0.0)) != 0.0:
        raise RuntimeError("v7.1 strict UDA: target-GT training masks are forbidden")
    target_coordinates_all = coordinates_from_mask(target_mask_full)
    if os.environ.get("MICROBLOCK_TARGET", "0").strip() == "1":
        # Proposal 4: 2x2 micro-blocks from the image (no target GT), fixed pool size.
        height, width = target_mask_full.shape
        max_blocks = max(1, int(args.target_train_max_samples) // 4)
        stride = max(1, int(np.sqrt((height * width) / max(1, max_blocks))))
        blocks = []
        for row in range(0, max(1, height - 1), stride):
            for col in range(0, max(1, width - 1), stride):
                if target_mask_full[row:row + 2, col:col + 2].all():
                    blocks.append(((row, col), (row, col + 1),
                                   (row + 1, col), (row + 1, col + 1)))
                if len(blocks) >= max_blocks:
                    break
            if len(blocks) >= max_blocks:
                break
        coords = [pair for block in blocks for pair in block]
        target_coordinates = np.asarray(coords, dtype=target_coordinates_all.dtype)
        print(f"[MICROBLOCK] blocks={len(blocks)} coords={len(target_coordinates)}")
    else:
        subset = spatially_stratified_subset(
            target_coordinates_all,
            maximum=args.target_train_max_samples,
            seed=args.seed + 17,
            grid_size=args.target_sampling_grid,
            stratified_fraction=args.target_sampling_stratified_fraction,
        )
        target_coordinates = target_coordinates_all[subset]
    _spec_path = os.environ.get("SPEC_TEACHER", "").strip()
    if _spec_path:
        import numpy as _np
        _sd = _np.load(_spec_path)
        _cmap = {tuple(_c): _i for _i, _c in enumerate(_sd["coords"].tolist())}
        _rows = [_cmap.get(tuple(_c), -1) for _c in target_coordinates.tolist()]
        _arr = _np.zeros((len(_rows), _sd["probs"].shape[1]), dtype=_np.float32)
        _vk = _np.array(_rows) >= 0
        _arr[_vk] = _sd["probs"][_np.array(_rows)[_vk]]
        args._spec_teacher = torch.from_numpy(_arr)
        args._spec_valid = torch.from_numpy(_arr.sum(1) > 0)
        print(f"[SPEC-TEACHER] loaded {_spec_path} matched={int(_vk.sum())}/{len(_rows)}")
    print(f"[TARGET-MASK] image-derived unlabeled scene: {len(target_coordinates)}")
    neighbor_ids = build_neighbor_ids(
        target_coordinates,
        radius=args.neighbor_radius,
        max_neighbors=args.max_neighbors,
    )

    source_train_dataset = PatchDataset(
        source_scene.image,
        source_train_coordinates,
        patch_size=args.patch_size,
        labels=source_train_labels,
        augment=True,
    )
    # Optional diffusion generative augmentation (data-level only).
    if os.environ.get("DIFFUSION_AUG", "").strip() == "1":
        from diffusion_aug import build_synthetic_dataset

        synthetic = build_synthetic_dataset(
            source_scene.image,
            source_train_coordinates,
            source_train_labels,
            target_image,
            patch_size=int(args.patch_size),
            num_classes=int(num_classes),
            device=device,
            seed=int(args.seed),
            per_class=int(os.environ.get("DIFFUSION_PER_CLASS", "40")),
            train_steps=int(os.environ.get("DIFFUSION_STEPS", "300")),
        )
        source_train_dataset = data.ConcatDataset([source_train_dataset, synthetic])
        source_train_labels = np.concatenate([
            source_train_labels, np.asarray(synthetic.labels, dtype=np.int64)])
    source_validation_dataset = (
        PatchDataset(
            source_scene.image,
            source_validation_coordinates,
            patch_size=args.patch_size,
            labels=source_validation_labels,
            augment=False,
        )
        if len(source_validation_coordinates) > 0
        else None
    )
    target_dataset = PatchDataset(
        target_image,
        target_coordinates,
        patch_size=args.patch_size,
        labels=None,
        augment=False,
    )

    counts = np.bincount(source_train_labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    class_weights = (counts.mean() / counts) ** float(args.source_class_weight_power)
    class_weights = class_weights / class_weights.mean()
    # Weak-class CE weighting (env gated, reuses the existing supervised loss).
    _weak_env = os.environ.get("WEAK_CLASS_IDS", "").strip()
    if _weak_env:
        _weights = np.asarray(class_weights, dtype=np.float64).copy()
        _factor = float(os.environ.get("WEAK_CLASS_WEIGHT", "1.5"))
        for _class_id in [int(v) for v in _weak_env.split(",") if v.strip()]:
            if 0 <= _class_id < len(_weights):
                _weights[_class_id] *= _factor
        _weights = _weights / _weights.mean()
        class_weights = _weights
    source_sampler_power = float(args.source_sampler_power)
    sample_weights = (counts.mean() / counts[source_train_labels]) ** source_sampler_power

    source_generator = torch.Generator().manual_seed(args.seed + 101)
    target_generator = torch.Generator().manual_seed(args.seed + 202)
    sampler_generator = torch.Generator().manual_seed(args.seed + 303)
    source_steps = (int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0
                    else max(int(args.min_steps_per_epoch),
                             len(source_train_dataset) // args.batch_size))
    if source_steps < 1:
        raise ValueError("source_steps must be >=1")
    # Replacement does not create new labels; it prevents zero-step epochs.
    source_sampler = data.WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=source_steps * args.batch_size,
        replacement=True,
        generator=sampler_generator,
    )
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})

    source_loader = data.DataLoader(
        source_train_dataset,
        batch_size=args.batch_size,
        sampler=source_sampler,
        drop_last=True,
        generator=source_generator,
        **loader_kwargs,
    )
    target_loader = data.DataLoader(
        target_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(target_dataset) >= args.batch_size,
        generator=target_generator,
        **loader_kwargs,
    )
    eval_kwargs = {
        "num_workers": min(args.num_workers, 4),
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    source_validation_loader = (
        data.DataLoader(
            source_validation_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            **eval_kwargs,
        )
        if source_validation_dataset is not None
        else None
    )
    target_fit_loader = data.DataLoader(
        target_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **eval_kwargs,
    )
    return {
        "source_loader": source_loader,
        "target_loader": target_loader,
        "target_fit_loader": target_fit_loader,
        "source_validation_loader": source_validation_loader,
        "target_image": target_image,
        "target_coordinates": target_coordinates,
        "neighbor_ids": torch.as_tensor(neighbor_ids, dtype=torch.long, device=device),
        "num_classes": num_classes,
        "bands": bands,
        "class_weights": torch.as_tensor(class_weights, dtype=torch.float32, device=device),
        "alignment": alignment,
        "source_samples": len(source_train_dataset),
        "target_samples": len(target_dataset),
    }


def build_target_evaluation_loader(
    args: argparse.Namespace,
    target_image: np.ndarray,
) -> data.DataLoader:
    ground_truth = load_target_ground_truth_only(args.data_path, args.target_name, args.num_classes)
    if ground_truth.shape != target_image.shape[:2]:
        raise ValueError(
            f"Target image and ground-truth shapes differ: {target_image.shape[:2]} vs {ground_truth.shape}."
        )
    valid = (ground_truth > 0) & (np.linalg.norm(target_image, axis=-1) > 0)
    coordinates = coordinates_from_mask(valid)
    labels = labels_at_coordinates(ground_truth, coordinates) - 1
    if os.environ.get("SPECTRAL_PCA", "").strip() not in ("", "0"):
        compute_spectral_pca(
            target_image, int(os.environ.get("SPECTRAL_PCA", "30")), seed=0)
    if os.environ.get("PRETRAIN_FE", "").strip() == "1":
        train_target_autoencoder(
            target_image, int(os.environ.get("PRETRAIN_FE_LATENT", "32")), seed=0)
    dataset = PatchDataset(
        target_image,
        coordinates,
        patch_size=args.patch_size,
        labels=labels,
        augment=False,
    )
    return data.DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )




def build_target_adaptation_loader(
    args: argparse.Namespace,
    target_image: np.ndarray,
) -> data.DataLoader:
    """Label-free target loader for optional adaptation (TENT / AdaBN).

    Strict protocol: sample ALL valid target pixels (image mask only), never the
    ground-truth mask.  ``build_target_evaluation_loader`` must stay reserved for
    scoring after predictions are frozen.
    """
    valid = np.linalg.norm(target_image, axis=-1) > 0
    coordinates = coordinates_from_mask(valid)
    if os.environ.get("SPECTRAL_PCA", "").strip() not in ("", "0"):
        compute_spectral_pca(
            target_image, int(os.environ.get("SPECTRAL_PCA", "30")), seed=0)
    if os.environ.get("PRETRAIN_FE", "").strip() == "1":
        train_target_autoencoder(
            target_image, int(os.environ.get("PRETRAIN_FE_LATENT", "32")), seed=0)
    dataset = PatchDataset(
        target_image,
        coordinates,
        patch_size=args.patch_size,
        labels=None,
        augment=False,
    )
    return data.DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )


def prototype_align_flagment_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "prototype_align_flag", False))


def run_epoch(
    epoch: int,
    total_epoch_index: int,
    total_schedule_epochs: int,
    args: argparse.Namespace,
    student: DualReliabilityEncoder,
    teacher: DualReliabilityEncoder,
    prat: PhaseReliabilityResidualAmplitudeTransfer,
    memory: ReliabilityPrototypeMemory,
    source_loader: data.DataLoader,
    target_loader: data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    class_weights: torch.Tensor,
    device: torch.device,
    refinement: bool,
    alignment_state: dict | None = None,
    target_iter_holder: list | None = None,
) -> dict[str, float]:
    if not hasattr(args, "pseudo_mode"):
        if not hasattr(args, "ablation_id"):
            args.ablation_id = "full"
        args = apply_ablation_profile(args)
    student.train()
    teacher.eval()
    lr = cosine_learning_rate(
        optimizer,
        total_epoch_index,
        total_schedule_epochs,
        args.refine_lr if refinement else args.lr,
        minimum_lr=1.0e-6,
        warmup_epochs=2 if refinement else 5,
    )
    # A1 (CONTINUOUS_TARGET=1): persistent iterator => the target pool is
    # traversed continuously across epochs instead of re-shuffling each epoch.
    if target_iter_holder is not None:
        target_iterator = target_iter_holder[0]
    else:
        target_iterator = iter(target_loader)
    accumulator: dict[str, float] = {}
    batches = 0

    if bool(getattr(args, "use_early_target_adaptation", False)):
        memory_update_start = 1
    else:
        memory_update_start = int(getattr(args, "memory_update_start_epoch", args.pseudo_start_epoch))
    target_adaptation = (
        args.pseudo_mode != "off"
        and (refinement or epoch >= memory_update_start)
    )
    if os.environ.get("PSEUDO_CURRICULUM", "0").strip() == "1":
        _base_margin = float(getattr(args, "_base_pseudo_margin", args.pseudo_margin))
        if not hasattr(args, "_base_pseudo_margin"):
            args._base_pseudo_margin = _base_margin
        _prog = min(1.0, max(0.0, float(epoch) / max(1, int(args.epochs))))
        memory.pseudo_margin = _base_margin * (1.4 - 0.8 * _prog)
    pseudo_ramp = (
        0.0 if not target_adaptation else
        (1.0 if refinement else cosine_ramp(epoch, args.pseudo_start_epoch, args.pseudo_warm_epochs))
    )
    snapshot = maturity_snapshot(memory,
        min_samples=int(args.alignment_maturity_min_samples),
        min_classes=int(args.alignment_maturity_min_classes))
    # Do not align until unlabeled predictions show nontrivial maturity.
    if alignment_state is not None and snapshot['maturity'] >= float(args.alignment_maturity_min_value):
        alignment_state['active_epochs'] = int(alignment_state.get('active_epochs', 0)) + 1
        if alignment_state.get('first_epoch') is None:
            alignment_state['first_epoch'] = epoch
    alignment_active_epochs = int(alignment_state.get('active_epochs', 0)) if alignment_state else 0
    maturity_factor = (min(1.0, snapshot['maturity'] / max(1e-6, args.alignment_maturity_min_value))
        if args.align_maturity_gate else 1.0)
    style_strength = (
        args.prat_style_max * cosine_ramp(epoch, 1, args.prat_warm_epochs)
        if args.use_prat else 0.0
    )

    for source_x, source_y in source_loader:
        try:
            target_x, target_ids = next(target_iterator)
        except StopIteration:
            target_iterator = iter(target_loader)
            if target_iter_holder is not None:
                target_iter_holder[0] = target_iterator
            target_x, target_ids = next(target_iterator)

        source_x = source_x.to(device, non_blocking=True)
        source_y = source_y.to(device, non_blocking=True)
        target_x = target_x.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)

        with torch.no_grad():
            if args.use_prat:
                if (os.environ.get("CTX_CH", "0").strip() == "1" or os.environ.get("CTX_DERIV", "0").strip() == "1") and source_x.shape[1] > getattr(prat, "bands", 0):
                    _pb = int(getattr(prat, "bands", source_x.shape[1]))
                    _styled_main, prat_metadata = prat(source_x[:, :_pb], target_x[:, :_pb], style_strength)
                    styled_source = torch.cat([_styled_main, source_x[:, _pb:]], dim=1)
                else:
                    styled_source, prat_metadata = prat(source_x, target_x, style_strength)
            else:
                styled_source = source_x
                prat_metadata = zero_prat_metadata(source_x)

            teacher_target = None
            teacher_probability = None
            strong_target = None
            if target_adaptation:
                strong_target = strong_target_augmentation(target_x, args)
                set_runtime_domain("target")
                with autocast_context(device, args.amp):
                    teacher_target = teacher(target_x)
                teacher_probability = reliable_output_probability(teacher_target)
                _pt = float(os.environ.get("PSEUDO_TEMP", "0") or 0)
                if _pt > 0.0:
                    teacher_probability = teacher_probability.clamp_min(1e-8) ** (1.0 / _pt)
                    teacher_probability = teacher_probability / teacher_probability.sum(
                        dim=1, keepdim=True).clamp_min(1e-8)
                if getattr(args, "_spec_teacher", None) is not None:
                    _g = float(os.environ.get("SPEC_TEACHER_GAMMA", "0.2"))
                    _ids_cpu = target_ids.detach().cpu()
                    _st = args._spec_teacher[_ids_cpu].to(teacher_probability.device).float()
                    _ok = args._spec_valid[_ids_cpu].to(teacher_probability.device)
                    _st = _st * _ok[:, None].float()
                    teacher_probability = ((1.0 - _g) * teacher_probability + _g * _st)
                    teacher_probability = teacher_probability / teacher_probability.sum(
                        dim=1, keepdim=True).clamp_min(1e-8)
                if args.use_prototype_veto or args.use_target_prototypes:
                    teacher_probability = memory.refine_probabilities(
                        teacher_probability, teacher_target.features
                    )
                if os.environ.get("KNN_PROP", "0").strip() == "1":
                    with torch.no_grad():
                        _f = F.normalize(teacher_target.features.float(), dim=1)
                        _sim = _f @ _f.t()
                        _sim.fill_diagonal_(-1e4)
                        _k = min(int(os.environ.get("KNN_K", "5")), _sim.size(0) - 1)
                        if _k > 0:
                            _top = torch.topk(_sim, k=_k, dim=1)
                            _w = torch.softmax(_top.values / 0.10, dim=1)
                            _nb = teacher_probability[_top.indices]
                            _prop = (_w[:, :, None] * _nb).sum(dim=1)
                            _g = float(os.environ.get("KNN_GAMMA", "0.2"))
                            teacher_probability = ((1.0 - _g) * teacher_probability
                                                   + _g * _prop)
                            teacher_probability = teacher_probability / teacher_probability.sum(
                                dim=1, keepdim=True).clamp_min(1e-8)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, args.amp):
            set_runtime_domain("source")
            source_output = student(source_x)
            styled_output = student(styled_source) if args.use_prat else source_output
            set_runtime_domain("target")
            target_output = student(target_x) if target_adaptation else None
            strong_target_output = student(strong_target) if target_adaptation else None

            source_loss = F.cross_entropy(
                source_output.logits,
                source_y,
                weight=class_weights,
                label_smoothing=args.label_smoothing,
            )
            styled_supervision = (
                F.cross_entropy(
                    styled_output.logits,
                    source_y,
                    weight=class_weights,
                    label_smoothing=args.label_smoothing,
                ) if args.use_prat else source_loss.new_tensor(0.0)
            )
            if args.use_spectral_aux and source_output.spectral_logits is not None:
                spectral_terms = [
                    F.cross_entropy(source_output.context_logits, source_y, weight=class_weights),
                    F.cross_entropy(source_output.spectral_logits, source_y, weight=class_weights),
                ]
                if args.use_prat:
                    spectral_terms.extend([
                        F.cross_entropy(styled_output.context_logits, source_y, weight=class_weights),
                        F.cross_entropy(styled_output.spectral_logits, source_y, weight=class_weights),
                    ])
                spectral_aux = torch.stack(spectral_terms).mean()
            else:
                spectral_aux = source_loss.new_tensor(0.0)

            if args.use_prat:
                transfer_weight = (
                    prat_metadata["sample_reliability"].to(device)
                    * (prat_metadata["sample_transfer"].to(device) + 0.01).sqrt()
                ).clamp_min(1e-4)
                pair_loss, _ = style_pair_loss(source_output, styled_output, transfer_weight)
            else:
                pair_loss = source_loss.new_tensor(0.0)

            scale_inputs = [source_output.scale_weights]
            if args.use_prat:
                scale_inputs.append(styled_output.scale_weights)
            if target_adaptation and target_output is not None:
                if args.include_target_scale_mi:
                    scale_inputs.append(target_output.scale_weights)
            scale_mi = (
                scale_mutual_information_loss(torch.cat(scale_inputs, dim=0))
                if len(scale_inputs) > 1 else source_loss.new_tensor(0.0)
            )

        with torch.no_grad():
            prototype_features = [source_output.features.detach()]
            prototype_labels = [source_y]
            if args.use_prat:
                prototype_features.append(styled_output.features.detach())
                prototype_labels.append(source_y)
            prototype_logits = [source_output.logits.detach()]
            if args.use_prat:
                prototype_logits.append(styled_output.logits.detach())
            memory.update_source_prototypes(
                torch.cat(prototype_features, dim=0),
                torch.cat(prototype_labels, dim=0),
                torch.cat(prototype_logits, dim=0),
            )

            open_set_unknown = None
            if target_adaptation:
                assert target_output is not None and strong_target_output is not None
                assert teacher_target is not None and teacher_probability is not None
                target_probability = F.softmax(target_output.logits.detach().float(), dim=1)
                strong_probability = F.softmax(strong_target_output.logits.detach().float(), dim=1)
                if args.pseudo_mode == "current":
                    reliability_batch = memory.current_pseudo_batch(
                        target_ids,
                        teacher_probability,
                        target_probability,
                        strong_probability,
                    )
                else:
                    reliability_batch = memory.update(
                        target_ids,
                        teacher_probability,
                        target_probability,
                        teacher_target.features,
                        strong_probability,
                    )
                if os.environ.get("PSEUDO_AUDIT", "0").strip() == "1":
                    _nc = int(args.num_classes)
                    _aud = getattr(memory, "_audit", None)
                    if _aud is None or getattr(memory, "_audit_ep", -1) != epoch:
                        if _aud is not None:
                            _tot = float(_aud["w"].sum().item()) + 1e-9
                            print(f"[PSEUDO-AUDIT] ep={_aud['ep']} steps={_aud['steps']} "
                                  f"cand={[int(v) for v in _aud['cand'].tolist()]} "
                                  f"accepted={[int(v) for v in _aud['acc'].tolist()]} "
                                  f"weight_share={[round(float(v) / _tot, 3) for v in _aud['w']]}",
                                  flush=True)
                        _aud = {"ep": epoch, "steps": 0,
                                "cand": torch.zeros(_nc), "acc": torch.zeros(_nc),
                                "w": torch.zeros(_nc)}
                        memory._audit = _aud
                        memory._audit_ep = epoch
                    with torch.no_grad():
                        _tp_ = teacher_target.logits.argmax(1)
                        _fp_ = reliability_batch.labels
                        _stb_ = reliability_batch.stable_mask
                        _rel_ = reliability_batch.reliability
                        _aud["steps"] += 1
                        _aud["cand"] += torch.bincount(_tp_, minlength=_nc).float().cpu()
                        if bool(_stb_.any()):
                            _sel_ = _fp_[_stb_]
                            _aud["acc"] += torch.bincount(_sel_, minlength=_nc).float().cpu()
                            _wgt_ = _rel_[_stb_].detach().pow(1.5).clamp_min(1e-4)
                            _wacc = torch.zeros(_nc, dtype=_wgt_.dtype, device=_wgt_.device)
                            _wacc.index_add_(0, _sel_, _wgt_)
                            _aud["w"] += _wacc.float().cpu()
                if (os.environ.get("PSEUDO_STATS", "0").strip() == "1"
                        and getattr(memory, "_stats_ep", -1) != epoch):
                    memory._stats_ep = epoch
                    with torch.no_grad():
                        _hard2 = reliability_batch.labels
                        _soft2 = teacher_target.logits.detach().float().argmax(1)
                        _dis_all = float(_hard2.ne(_soft2).float().mean().item())
                        _stb2 = reliability_batch.stable_mask
                        _dis_sel = float(_hard2[_stb2].ne(_soft2[_stb2]).float().mean().item()) if bool(_stb2.any()) else 0.0
                        print(f"[HARDSOFT] ep={epoch} disagree_all={_dis_all:.4f} disagree_selected={_dis_sel:.4f}", flush=True)
                # A perturbation test that does not reuse the stable_mask as evidence.
                # This attenuates (does not hard-reject) pseudo-supervision when
                # the prediction is brittle under a smooth spectral response change.
                if args.independent_target_reweight:
                    with torch.no_grad():
                        probe_x = independent_spectral_view(target_x, float(getattr(args, "probe_strength", 0.025)))
                        with autocast_context(device, args.amp):
                            probe_output = teacher(probe_x)
                        probe_prob = F.softmax(probe_output.logits.float(), dim=1)
                        base_prob = F.softmax(teacher_target.logits.float(), dim=1)
                        agreement_score = js_agreement(base_prob, probe_prob)
                        same = base_prob.argmax(1).eq(probe_prob.argmax(1))
                        agreement_score = agreement_score * same.float()
                        if args.independent_target_reweight:
                            reliability_batch.reliability = (
                                reliability_batch.reliability *
                                (0.4 + 0.6 * agreement_score).detach())
                # P0: open-set virtual-class assignment (Sinkhorn with dustbin).
                # Unknown-class target samples are removed from pseudo supervision
                # instead of being forced into a shared class.
                if os.environ.get("OPEN_SET_OT", "").strip() == "1":
                    frac = float(os.environ.get("OPEN_SET_FRAC", "0.1"))
                    if frac > 0.0:
                        with torch.no_grad():
                            teacher_log_prob = torch.log(
                                teacher_probability.float().clamp_min(1e-8))
                            assignment, unknown_mask = sinkhorn_assignment(
                                teacher_log_prob,
                                unknown_frac=frac,
                                temperature=float(os.environ.get("OPEN_SET_TAU", "0.05")),
                            )
                            reliability_batch.stable_mask = (
                                reliability_batch.stable_mask & (~unknown_mask))
                            open_set_unknown = unknown_mask.float().mean()
                # P5: class-pair margin exclusion for pseudo labels.
                p5_margin = float(os.environ.get("P5_MARGIN", "0"))
                p5_pairs_env = os.environ.get("P5_PAIRS", "").strip()
                if p5_margin > 0.0 and p5_pairs_env:
                    pairs = []
                    for part in p5_pairs_env.split(";"):
                        if "," in part:
                            left, right = part.split(",")[:2]
                            pairs.append((int(left), int(right)))
                    if pairs:
                        log_prob = torch.log(teacher_probability.float().clamp_min(1e-8))
                        labels_now = reliability_batch.labels
                        exclude = torch.zeros_like(reliability_batch.stable_mask)
                        for left, right in pairs:
                            pair_mask = labels_now.eq(left) | labels_now.eq(right)
                            margin = (log_prob[:, left] - log_prob[:, right]).abs()
                            exclude = exclude | (pair_mask & margin.lt(p5_margin))
                        reliability_batch.stable_mask = reliability_batch.stable_mask & (~exclude)
                # Plan 5: late-phase weak-class secondary rescue (epoch >= start).
                p5_late_start = int(os.environ.get("P5_LATE_START", "0"))
                p5_late_quota = int(os.environ.get("P5_LATE_QUOTA", "0"))
                if (p5_late_start > 0 and p5_late_quota > 0 and epoch >= p5_late_start
                        and reliability_batch.labels.numel() > 0):
                    old_quota = memory.pseudo_min_per_class
                    memory.pseudo_min_per_class = p5_late_quota
                    try:
                        thresholds = memory.class_thresholds()[reliability_batch.labels]
                        reliability_batch.stable_mask = memory._min_class_quota_mask(
                            reliability_batch.labels, reliability_batch.reliability,
                            reliability_batch.confidence, reliability_batch.margin,
                            thresholds, reliability_batch.stable_mask, target_ids)
                    finally:
                        memory.pseudo_min_per_class = old_quota
            else:
                fallback_probability = F.softmax(source_output.logits.detach().float(), dim=1)
                reliability_batch = memory.empty_batch(fallback_probability)

        # Stage 2: target-domain credibility (no target GT), used as a soft
        # weight for CORAL / LMMD / CCA.  Warm-up keeps w == 1 early on.
        # STAGE2_GATING=1 -> full signals (conf x view x spatial x proto margin)
        # STAGE2_GATING=2 -> Stage-2b: prototype margin only, max downweight beta,
        #                    applied to CORAL + CCA only (not LMMD).
        stage2_mode = os.environ.get("STAGE2_GATING", "").strip()
        stage2_gating = stage2_mode in ("1", "2")
        stage2_weights = None
        if (
            stage2_gating
            and target_adaptation
            and teacher_target is not None
            and reliability_batch is not None
            and reliability_batch.labels.numel() > 0
        ):
            with torch.no_grad():
                stage2_weights = target_credibility(
                    teacher_target.features,
                    memory.source_prototypes,
                    memory.source_valid,
                    reliability_batch.confidence,
                    reliability_batch.reliability,
                    epoch=epoch,
                    warmup_epochs=int(os.environ.get("STAGE2_WARMUP", "10")),
                    mode=("proto" if stage2_mode == "2" else "full"),
                    beta=float(os.environ.get("STAGE2_BETA", "0.25" if stage2_mode == "2" else "1.0")),
                )

        with autocast_context(device, args.amp):
            metric_loss = source_metric_loss(
                source_output.features,
                source_y,
                memory.source_prototypes,
                memory.source_valid,
            )
            if target_adaptation:
                assert target_output is not None and strong_target_output is not None and teacher_target is not None
                if os.environ.get("CROSS_MIXUP", "0").strip() == "1":
                    _lam = float(np.random.beta(0.3, 0.3))
                    _mix_x = _lam * source_x + (1.0 - _lam) * strong_target
                    _mix_logits = student(_mix_x).logits
                    _w = reliability_batch.stable_mask.float()
                    _mix_src = F.cross_entropy(_mix_logits, source_y, weight=class_weights,
                                               label_smoothing=args.label_smoothing)
                    _tgt_ce = F.cross_entropy(_mix_logits, reliability_batch.labels, reduction="none")
                    _mix_tgt = (_tgt_ce * _w).sum() / _w.sum().clamp_min(1.0)
                    mixed_aux = 0.1 * (_lam * _mix_src + (1.0 - _lam) * _mix_tgt)
                else:
                    mixed_aux = source_loss.new_tensor(0.0)
                _pseudo_logits = strong_target_output.logits
                if (os.environ.get("DHS_HEAD", "0").strip() == "1"
                        and hasattr(student, "aux_classifier")):
                    _pseudo_logits = student.aux_classifier(strong_target_output.features)
                pseudo_loss = memory.weighted_pseudo_loss(
                    _pseudo_logits, reliability_batch
                )
                if os.environ.get("CLUSTER_PSEUDO", "0").strip() == "1":
                    _cl = memory.cluster_pseudo_labels(teacher_target.features)
                    if _cl is not None:
                        _w = reliability_batch.stable_mask.float()
                        _ce = F.cross_entropy(strong_target_output.logits, _cl, reduction="none")
                        pseudo_loss = pseudo_loss + 0.1 * (_ce * _w).sum() / _w.sum().clamp_min(1.0)
                teacher_losses = teacher_consistency_losses(
                    strong_target_output, teacher_target, reliability_batch.reliability
                )
            else:
                pseudo_loss = source_loss.new_tensor(0.0)
                teacher_losses = {
                    "soft": source_loss.new_tensor(0.0),
                }

            lmmd_term = source_loss.new_tensor(0.0)
            if (
                args.lambda_lmmd > 0.0
                and (args.align_maturity_gate or epoch >= args.lmmd_start_epoch)
                and target_adaptation
                and target_output is not None
                and reliability_batch is not None
                and reliability_batch.labels.numel() > 0
                and maturity_factor > 0.0
            ):
                lmmd_term = reliability_lmmd(
                    source_output.features, source_y, target_output.features,
                    reliability_batch.labels, reliability_batch.stable_mask,
                    reliability_batch.reliability, memory.num_classes,
                    min_samples=int(args.lmmd_min_samples),
                    extra_weights=(stage2_weights if stage2_mode == "1" else None))
            coral_term = source_loss.new_tensor(0.0)
            if args.lambda_coral > 0.0 and maturity_factor > 0.0 and target_adaptation and target_output is not None:
                coral_term = (
                    coral_loss_weighted(source_output.features, target_output.features, stage2_weights)
                    if stage2_weights is not None
                    else (class_conditional_coral(source_output.features, source_y,
                                    target_output.features, reliability_batch.labels,
                                    reliability_batch.stable_mask, memory.num_classes)
                          if os.environ.get("CLASS_CORAL", "0").strip() == "1"
                          else coral_loss(source_output.features, target_output.features))
                )
            # Label-free maturity and warmup gates are applied to all aligners.
            lmmd_time = (alignment_active_epochs if args.align_maturity_gate
                         else epoch - args.lmmd_start_epoch + 1)
            lmmd_warm = (min(1.0, max(0.0, lmmd_time /
                                     max(1, int(args.lmmd_warm_epochs))))
                         if int(args.lmmd_warm_epochs) > 0 else 1.0)
            effective_lmmd_lambda = args.lambda_lmmd * lmmd_warm * maturity_factor
            effective_coral_lambda = args.lambda_coral * maturity_factor
            cca_loss = source_loss.new_tensor(0.0)
            cca_lambda = float(args.lambda_cca)
            if (
                args.lambda_cca > 0.0
                and (args.align_maturity_gate or epoch >= args.cca_start_epoch)
                and target_adaptation
                and strong_target_output is not None
                and bool(memory.source_valid.all().item())
                and maturity_factor > 0.0
            ):
                _bridge_protos = None
                if (os.environ.get("PRAT_BRIDGE", "0").strip() == "1"
                        and args.use_prat and styled_output is not None):
                    with torch.no_grad():
                        _ps = int(getattr(args, "num_classes", 0))
                        _fs = F.normalize(source_output.features.detach().float(), dim=1)
                        _fst = F.normalize(styled_output.features.detach().float(), dim=1)
                        _protos = []
                        for _c in range(_ps):
                            _m = source_y.eq(_c)
                            if int(_m.sum()) == 0:
                                _protos.append(memory.source_prototypes[_c])
                                continue
                            _ms = F.normalize(_fs[_m].mean(0), dim=0)
                            _mst = F.normalize(_fst[_m].mean(0), dim=0)
                            _protos.append(F.normalize(0.5 * _ms + 0.5 * _mst, dim=0))
                        _bridge_protos = torch.stack(_protos)
                cca_loss = memory.class_conditional_alignment(
                    strong_target_output.features,
                    temperature=float(args.cca_temperature),
                    sample_weights=stage2_weights,
                    source_prototypes=_bridge_protos,
                )
                # CCA warm-up: 从 0 线性升到 lambda_cca
                warm = int(getattr(args, "cca_warm_epochs", 0))
                if warm > 0:
                    used = (alignment_active_epochs if args.align_maturity_gate else epoch - args.cca_start_epoch)
                    progress = min(1.0, max(0.0, used / max(1, warm)))
                    cca_lambda = args.lambda_cca * progress

            cca_lambda *= maturity_factor

            soft_lambda = float(getattr(args, "lambda_soft_consistency", 0.12))
            if os.environ.get("TEACHER_SOFT_DECAY", "").strip() == "1" and epoch > 30:
                ratio = min(1.0, (epoch - 30) / 20.0)
                soft_lambda = soft_lambda * (1.0 - 0.67 * ratio)
            if os.environ.get("ALIGN_COVERAGE_SCALE", "0").strip() == "1":
                cov = float(reliability_batch.stable_mask.float().mean().item())
                cov_factor = min(1.0, max(0.5, 0.5 + cov))
                effective_coral_lambda *= cov_factor
                effective_lmmd_lambda *= cov_factor
                cca_lambda *= cov_factor
            if (os.environ.get("LEARNABLE_ALIGN_WEIGHTS", "0").strip() == "1"
                    and hasattr(student, "align_weight_logits")):
                w = torch.softmax(student.align_weight_logits.float(), dim=0) * 3.0
                effective_coral_lambda *= float(w[0].detach().item())
                effective_lmmd_lambda *= float(w[1].detach().item())
                cca_lambda *= float(w[2].detach().item())
            _supcon_w = (float(os.environ.get("SUPCON_W", "1.0"))
                         if os.environ.get("SUPCON", "0").strip() == "1" else 0.0)
            supcon_term = (supcon_loss(source_output.features, source_y)
                           if _supcon_w > 0.0 else source_loss.new_tensor(0.0))
            _bnm_w = 0.0
            bnm_term = source_loss.new_tensor(0.0)
            if os.environ.get("BNM", "0").strip() == "1" and target_output is not None:
                _bnm_ramp = min(1.0, max(0.0, (epoch - int(os.environ.get("BNM_START", "5")) + 1)
                                     / max(1, int(os.environ.get("BNM_RAMP", "10")))))
                _bnm_w = float(os.environ.get("BNM_W", "0.15")) * _bnm_ramp
                _probs = torch.softmax(target_output.logits.float(), dim=1)
                _sv = torch.linalg.svdvals(_probs)
                bnm_term = -_sv.sum() / float(_probs.size(0))
            _tcd_w = 0.0
            tcd_term = source_loss.new_tensor(0.0)
            if os.environ.get("TCD", "0").strip() == "1" and target_output is not None and target_adaptation:
                _tcd_cls = {int(x) for x in os.environ.get("TCD_CLASSES", "5,0").split(",") if x.strip()}
                _tcd_thr = float(os.environ.get("TCD_THR", "0.75"))
                _tcd_start = int(os.environ.get("TCD_START", "10"))
                _tcd_ramp = max(1, int(os.environ.get("TCD_RAMP", "15")))
                _tcd_prog = min(1.0, max(0.0, (epoch - _tcd_start + 1) / _tcd_ramp))
                _tprob = teacher_probability if "teacher_probability" in dir() else None
                if _tprob is not None and _tcd_prog > 0.0:
                    _conf, _pl = _tprob.max(dim=1)
                    _sel = _conf >= _tcd_thr
                    if _tcd_cls:
                        _cmsk = torch.zeros_like(_pl, dtype=torch.bool)
                        for _c in _tcd_cls:
                            _cmsk = _cmsk | _pl.eq(_c)
                        _sel = _sel & _cmsk
                    if int(_sel.sum()) >= 8:
                        _feat = F.normalize(strong_target_output.features.float(), dim=1)[_sel]
                        _tcd_label = _pl[_sel]
                        tcd_term = supcon_loss(_feat, _tcd_label,
                                               temperature=float(os.environ.get("TCD_TEMP", "0.1")))
                        _tcd_w = float(os.environ.get("TCD_W", "0.2")) * _tcd_prog
            _fixmatch_w = 0.0
            fixmatch_term = source_loss.new_tensor(0.0)
            _fm_strong = locals().get("strong_target_output")
            _fm_teacher = locals().get("teacher_probability")
            _fm_batch = locals().get("reliability_batch")
            if (os.environ.get("FIXMATCH", "0").strip() == "1"
                    and _fm_strong is not None and _fm_teacher is not None and _fm_batch is not None):
                _fm_thr = float(os.environ.get("FIXMATCH_THR", "0.95"))
                with torch.no_grad():
                    _fm_conf = _fm_teacher.max(1).values
                    _fm_mask = (_fm_conf >= _fm_thr) & _fm_batch.stable_mask
                    if _fm_mask.sum() < 8:
                        _fm_mask = (_fm_conf >= max(0.8, _fm_thr - 0.1)) & _fm_batch.stable_mask
                if int(_fm_mask.sum()) >= 8:
                    _fm_logits = _fm_strong.logits.float()
                    fixmatch_term = F.cross_entropy(
                        _fm_logits[_fm_mask], _fm_batch.labels[_fm_mask].long())
                    _fixmatch_w = float(os.environ.get("FIXMATCH_W", "0.5")) * pseudo_ramp
            # ---- gradient-conflict diagnostic (record only; default OFF) ----
            if os.environ.get("GRAD_DIAG", "0").strip() == "1":
                global _GD_STATE
                try:
                    _GD_STATE
                except NameError:
                    _GD_STATE = {}
                if _GD_STATE.get("epoch") != epoch:
                    _GD_STATE = {"epoch": epoch, "batch": 0}
                _gd_epochs = {int(v) for v in os.environ.get(
                    "GRAD_DIAG_EPOCHS", "1,5,15,25,40,50").split(",") if v.strip()}
                if epoch in _gd_epochs and _GD_STATE["batch"] < 3:
                    _GD_STATE["batch"] += 1
                    _grp_s = (source_loss
                              + (args.lambda_style_supervision if args.use_prat else 0.0) * styled_supervision
                              + args.lambda_spectral_aux * spectral_aux)
                    _grp_a = (cca_lambda * cca_loss
                              + effective_coral_lambda * coral_term
                              + effective_lmmd_lambda * lmmd_term)
                    _grp_t = (pseudo_ramp * args.lambda_pseudo * pseudo_loss
                              + pseudo_ramp * soft_lambda * teacher_losses["soft"])
                    _params = [q for q in student.parameters() if q.requires_grad]
                    _total = sum(int(q.numel()) for q in _params)
                    _grads = {}
                    for _gname, _gloss in (("s", _grp_s), ("a", _grp_a), ("t", _grp_t)):
                        student.zero_grad(set_to_none=True)
                        if torch.is_tensor(_gloss) and _gloss.requires_grad:
                            torch.autograd.backward(_gloss, retain_graph=True)
                        _parts = []
                        for _q in _params:
                            if _q.grad is not None:
                                _parts.append(_q.grad.detach().flatten())
                            else:
                                _parts.append(torch.zeros(_q.numel(), device=_q.device))
                        _grads[_gname] = (torch.cat(_parts) if _parts
                                          else torch.zeros(_total, device=device))
                    student.zero_grad(set_to_none=True)

                    def _cos(x, y):
                        return float(F.cosine_similarity(x.unsqueeze(0), y.unsqueeze(0)).item())

                    _rec = {
                        "seed": int(getattr(args, "seed", 0)), "epoch": int(epoch),
                        "batch": int(_GD_STATE["batch"]),
                        "cos_sa": round(_cos(_grads["s"], _grads["a"]), 4),
                        "cos_st": round(_cos(_grads["s"], _grads["t"]), 4),
                        "cos_at": round(_cos(_grads["a"], _grads["t"]), 4),
                        "norm_s": round(float(_grads["s"].norm()), 5),
                        "norm_a": round(float(_grads["a"].norm()), 5),
                        "norm_t": round(float(_grads["t"].norm()), 5),
                    }
                    print(f"[grad-diag] {_rec}", flush=True)
                    with open(f"/root/autodl-tmp/grad_diag_seed{int(getattr(args, 'seed', 0))}.jsonl",
                              "a", encoding="utf-8") as _gf:
                        import json as _json
                        _gf.write(_json.dumps(_rec) + "\n")
            # ---- alignment gradient-magnitude matching (GradNorm-style, env gated) ----
            _gm_scale = 1.0
            if (os.environ.get("ALIGN_GRADMATCH", "0").strip() == "1"
                    and target_adaptation and epoch >= 10
                    and (batches % max(1, int(os.environ.get("ALIGN_GM_EVERY", "10"))) == 0)):
                global _GM_STATE
                try:
                    _GM_STATE
                except NameError:
                    _GM_STATE = {}
                if _GM_STATE.get("epoch") != epoch:
                    _GM_STATE = {"epoch": epoch, "scale": 1.0}
                _g_s = (source_loss
                        + (args.lambda_style_supervision if args.use_prat else 0.0) * styled_supervision
                        + args.lambda_spectral_aux * spectral_aux)
                _g_a = (cca_lambda * cca_loss
                        + effective_coral_lambda * coral_term
                        + effective_lmmd_lambda * lmmd_term)
                _prm = [q for q in student.parameters() if q.requires_grad]
                _norms = {}
                for _nm, _gl in (("s", _g_s), ("a", _g_a)):
                    student.zero_grad(set_to_none=True)
                    if torch.is_tensor(_gl) and _gl.requires_grad:
                        torch.autograd.backward(_gl, retain_graph=True)
                    _norms[_nm] = float(sum(float(q.grad.norm()) ** 2
                                            for q in _prm if q.grad is not None) ** 0.5)
                student.zero_grad(set_to_none=True)
                if _norms["a"] > 0.0:
                    _cap = float(os.environ.get("ALIGN_GM_CAP", "4"))
                    _GM_STATE["scale"] = max(1.0, min(_cap, _norms["s"] / _norms["a"]))
                _gm_scale = float(_GM_STATE.get("scale", 1.0))
            total_loss = (
                source_loss
                + mixed_aux
                + (args.lambda_style_supervision if args.use_prat else 0.0) * styled_supervision
                + args.lambda_spectral_aux * spectral_aux
                + args.lambda_source_metric * metric_loss
                + (args.lambda_style_pair if args.use_prat else 0.0) * pair_loss
                + args.lambda_scale_mi * scale_mi
                + _gm_scale * effective_coral_lambda * coral_term
                + _gm_scale * effective_lmmd_lambda * lmmd_term
                + _gm_scale * cca_lambda * cca_loss
                + pseudo_ramp * args.lambda_pseudo * pseudo_loss
                + pseudo_ramp * soft_lambda * teacher_losses["soft"]
                + _supcon_w * supcon_term
                + _bnm_w * bnm_term
                + _tcd_w * tcd_term
                + _fixmatch_w * fixmatch_term
            )

            # Paper-level four-family view (logging only; total_loss above is
            # numerically unchanged, so accuracy is identical).
            family_totals_map: dict[str, torch.Tensor] = {}
            if epoch in (1, args.epochs):
                family_values = {
                    "source_ce": source_loss.detach(),
                    "prat_styled_ce": ((args.lambda_style_supervision if args.use_prat else 0.0) * styled_supervision).detach(),
                    "spectral_aux_ce": (args.lambda_spectral_aux * spectral_aux).detach(),
                    "cca": (cca_lambda * cca_loss).detach(),
                    "source_metric": (args.lambda_source_metric * metric_loss).detach(),
                    "coral": (effective_coral_lambda * coral_term).detach(),
                    "lmmd": (effective_lmmd_lambda * lmmd_term).detach(),
                    "style_pair": ((args.lambda_style_pair if args.use_prat else 0.0) * pair_loss).detach(),
                    "scale_mi": (args.lambda_scale_mi * scale_mi).detach(),
                    "teacher_soft": (pseudo_ramp * soft_lambda * teacher_losses["soft"]).detach(),
                    "pseudo_ce": (pseudo_ramp * args.lambda_pseudo * pseudo_loss).detach(),
                }
                family_totals_map = family_totals(family_values)

        _spgtr_on = os.environ.get("SPGTR", "0").strip() == "1"
        if _spgtr_on:
            _src_group = (source_loss
                          + (args.lambda_style_supervision if args.use_prat else 0.0) * styled_supervision
                          + args.lambda_spectral_aux * spectral_aux)
            _adapt_group = total_loss - _src_group
            _params = [p for p in student.parameters() if p.requires_grad]
            _gs = torch.autograd.grad(scaler.scale(_src_group), _params,
                                      retain_graph=True, allow_unused=True)
            _gu = torch.autograd.grad(scaler.scale(_adapt_group), _params,
                                      retain_graph=False, allow_unused=True)
            _names = [n for n, p in student.named_parameters() if p.requires_grad]
            _cls_src_only = os.environ.get("SPGTR_CLS_SRC_ONLY", "1").strip() == "1"
            _conf_cnt, _tot_cnt = 0, 0
            with torch.no_grad():
                for _p, _a, _b, _n in zip(_params, _gs, _gu, _names):
                    _a = torch.zeros_like(_p) if _a is None else _a
                    _b = torch.zeros_like(_p) if _b is None else _b
                    if _cls_src_only and _n.startswith("classifier."):
                        _g = _a
                    else:
                        _dot = (_a * _b).sum()
                        _tot_cnt += 1
                        if _dot < 0:
                            _conf_cnt += 1
                            _b = _b - (_dot / (_a.pow(2).sum() + 1e-12)) * _a
                        _g = _a + _b
                    _p.grad = _g
            _conflict_ratio = _conf_cnt / max(1, _tot_cnt)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if os.environ.get("SPGTR_LOG", "1").strip() == "1":
                print(f"[SPGTR] conflict_ratio={_conflict_ratio:.3f} cls_src_only={_cls_src_only}", flush=True)
        else:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        if getattr(args, "use_ema_teacher", True):
            update_ema(student, teacher, args.ema_decay)
        else:
            teacher.load_state_dict(student.state_dict())

        batch_values = {
            "loss": total_loss.detach(),
                "align_gm_scale": torch.tensor(float(_gm_scale)),
                "fixmatch": fixmatch_term.detach(),
            "sup": source_loss.detach(),
            "style_sup": styled_supervision.detach(),
            "pseudo": pseudo_loss.detach(),
            "pseudo_effective": pseudo_loss.detach() * float(pseudo_ramp),
            "soft": teacher_losses["soft"].detach(),
            "metric": metric_loss.detach(),
            "style_pair": pair_loss.detach(),
            "scale_mi": scale_mi.detach(),
            "selected": reliability_batch.stable_mask.float().mean().detach(),
            "reliability": reliability_batch.reliability.mean().detach(),
            "transfer": prat_metadata["mean_transfer"].detach(),
            "lmmd": lmmd_term.detach(),
            "cca": cca_loss.detach(),
            "maturity": source_loss.new_tensor(snapshot['maturity']),
            "alignment_scale": source_loss.new_tensor(maturity_factor),
            "alignment_active_epochs": source_loss.new_tensor(alignment_active_epochs),
            "lmmd_scale": source_loss.new_tensor(effective_lmmd_lambda),
            "unknown": (
                open_set_unknown.detach()
                if open_set_unknown is not None
                else source_loss.new_tensor(0.0)
            ),
            "cred_mean": (
                stage2_weights.mean().detach()
                if stage2_weights is not None
                else source_loss.new_tensor(0.0)
            ),
            **{name: value.detach() for name, value in family_totals_map.items()},
        }
        for key, value in batch_values.items():
            accumulator[key] = accumulator.get(key, 0.0) + float(value.float().item())
        batches += 1

    metrics = {key: value / max(1, batches) for key, value in accumulator.items()}
    metrics.update({
        "lr": float(lr),
        "pseudo_ramp": float(pseudo_ramp),
        "style_strength": float(style_strength),
    })
    return metrics

_RECORDED_ENV_KEYS = (
    "ABL_POOL_CENTER_SIZE", "ADAPTIVE_CREATE_SIM", "ADAPTIVE_MEMORY", "ALIGN_COVERAGE_SCALE",
    "ALIGN_MATURITY_GATE", "AMPLITUDE_OVERRIDE", "AMP_BF16", "ANCHOR_MODE", "ASPP_DILATIONS",
    "BACKBONE", "BNM", "BNM_RAMP", "BNM_START", "BNM_W", "BOUNDED_CLASS_FLOOR", "CCA_DIAG",
    "CLASS_CORAL", "CLUSTER_PSEUDO", "CROSS_MIXUP", "CRRE", "CTX_CH", "CTX_DERIV", "CTX_EXTRA_CH",
    "CTX_W", "CTX_WIN", "CURRICULUM_CONF", "CURRICULUM_EXTRA", "CURRICULUM_WARM", "DHS_HEAD",
    "DIFFUSION_AUG", "DIFFUSION_PER_CLASS", "DIFFUSION_STEPS", "DSBN", "EDGE_ENHANCE", "EDGE_GAIN",
    "EMA_SCHEDULE", "FFT_AUG", "FFT_AUG_BETA", "FREQ_AUG_OFF", "FREQ_DUAL", "FUSION_LOGIT_MIX",
    "FUSION_NO_AVG_FALLBACK", "KNN_GAMMA", "KNN_K", "KNN_PROP", "LEARNABLE_ALIGN_WEIGHTS",
    "LEARNABLE_FUSION_DELTA", "LEARNABLE_POOL_TEMP", "LOOKAHEAD", "LOOKAHEAD_ALPHA", "LOOKAHEAD_K",
    "LOSS_ABL", "MICROBLOCK_TARGET", "MIXUP_AUG", "MIXUP_PROB", "MPROTO", "MPROTO_K",
    "MULTISCALE_PATCH", "MULTISCALE_SIZES", "NORMALIZE_MODE_OVERRIDE", "OPEN_SET_FRAC",
    "OPEN_SET_OT", "OPEN_SET_TAU", "P4_FILTER", "P4_FILTER_MAP", "P4_MOMENTUM", "P4_STATS",
    "P5_LATE_QUOTA", "P5_LATE_START", "P5_MARGIN", "P5_PAIRS", "P6_BOOST", "P6_CLASSES", "P6_LOWK",
    "P6_PROB", "PATCH_SIZE_OVERRIDE", "PRETRAIN_FE", "PRETRAIN_FE_LATENT", "PROB_MOMENTUM",
    "PROTOTYPE_STABILITY_RATE", "PSEUDO_AUDIT", "PSEUDO_CLASS_W", "PSEUDO_MODE_OVERRIDE",
    "PSEUDO_STATS", "SOURCE_SPATIAL", "SOURCE_SPATIAL_GRID", "SP3D", "SP3D_W", "SPECTRAL_PCA",
    "SPEC_TEACHER", "SPEC_TEACHER_GAMMA", "SPGTR", "SPGTR_CLS_SRC_ONLY", "SPGTR_LOG", "STAGE2_BETA",
    "STAGE2_GATING", "STAGE2_WARMUP", "SUPCON", "SUPCON_W", "TCD", "TCD_CLASSES", "TCD_RAMP",
    "TCD_START", "TCD_TEMP", "TCD_THR", "TCD_W", "TEACHER_SOFT_DECAY", "TGT_SCALE_PAD_FIX",
    "WEAK_CLASS_IDS", "WEAK_CLASS_WEIGHT"
)


def effective_config_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    """Effective (post-override) configuration actually used by this run."""
    lambda_keys = (
        "lambda_style_supervision", "lambda_source_metric", "lambda_style_pair",
        "lambda_coral", "lambda_lmmd",
        "lambda_cca", "lambda_pseudo", "lambda_soft_consistency", "lambda_scale_mi",
        "lambda_spectral_aux",
    )
    snapshot: dict[str, Any] = {
        "ablation_id": str(getattr(args, "ablation_id", "")),
        "run_name": str(getattr(args, "run_name", "")),
        "dataset_pair": f"{getattr(args, 'source_name', '')}->{getattr(args, 'target_name', '')}",
        "seed": int(getattr(args, "seed", 0)),
        "patch_size": int(getattr(args, "patch_size", 0)),
        "spectral_fusion_mode": str(getattr(args, "spectral_fusion_mode", "")),
        "use_spectral_branch": bool(getattr(args, "use_spectral_branch", True)),
        "use_spectral_aux": bool(getattr(args, "use_spectral_aux", False)),
        "use_prat": bool(getattr(args, "use_prat", False)),
        "pseudo_mode": str(getattr(args, "pseudo_mode", "")),
        "use_probability_history": bool(getattr(args, "use_probability_history", False)),
        "pooling_mode": str(getattr(args, "pooling_mode", "")),
        "pool_center_size": int(getattr(args, "pool_center_size", 0)),
        "pool_alpha_logit": float(getattr(args, "pool_alpha_logit", 0.0)),
        "epochs": int(getattr(args, "epochs", 0)),
        "steps_per_epoch": int(getattr(args, "steps_per_epoch", 0)),
        "batch_size": int(getattr(args, "batch_size", 0)),
        "source_samples_per_class": int(getattr(args, "source_samples_per_class", 0)),
        "source_train_ratio": float(getattr(args, "source_train_ratio", 0.0)),
        "source_budget_train_fraction": float(getattr(args, "source_budget_train_fraction", 0.0)),
        "loss_lambdas": {key: float(getattr(args, key, 0.0)) for key in lambda_keys},
        "switches": {
            key: bool(getattr(args, key, False))
            for key in ("use_ema_teacher", "use_prat")
        },
        "noop_switches_requested": dict(
            getattr(args, "requested_noop_switches", {})
        ),
        "env": {key: os.environ.get(key, "") for key in _RECORDED_ENV_KEYS},
    }
    return snapshot


# Flags that were once wired to the objective but are now no-ops.  Kept in the
# CLI for backward compatibility; the audit below makes this explicit.
_NOOP_SWITCH_ANNOUNCED: set[str] = set()


def announce_noop_switches(args: argparse.Namespace) -> None:
    """Print one explicit deprecation line per historical no-op switch that was requested."""
    requested = dict(getattr(args, "requested_noop_switches", {}))
    for flag, reason in _NOOP_SWITCH_REASONS.items():
        if (bool(getattr(args, flag, False)) or bool(requested.get(flag, False))) and flag not in _NOOP_SWITCH_ANNOUNCED:
            _NOOP_SWITCH_ANNOUNCED.add(flag)
            print(f"[deprecated] {flag}=True is IGNORED: {reason}")


_NOOP_SWITCH_REASONS = {
    "use_view_score": "view-consistency component is always on; flag is ignored",
    "use_guard": "guard_model is created but never used inside run_epoch()",
    "use_confusion_loss": "no confusion-loss term exists in the total objective",
    "use_time_score": "memory.update() always uses 3 components (conf/view/spatial)",
    "use_feature_score": "memory.update() always uses 3 components (conf/view/spatial)",
    "use_spatial_reliability": "spatial component is always on; flag is ignored",
}


def audit_runtime_config(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """Write run_config.json and warn about no-op switches (Stage-0 audit)."""
    snapshot = effective_config_snapshot(args)
    announce_noop_switches(args)
    warnings = [
        f"{flag} is set but has no effect: {reason}"
        for flag, reason in _NOOP_SWITCH_REASONS.items()
        if bool(getattr(args, flag, False))
    ]
    if int(getattr(args, "pseudo_min_per_class", 0)) <= 0:
        warnings.append("pseudo_min_per_class=0: class-starvation rescue is disabled "
                        "(cempa_min_age / cempa_min_streak have no effect)")
    snapshot["audit_warnings"] = warnings
    (run_dir / "run_config.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[audit] effective fusion={snapshot['spectral_fusion_mode']} "
          f"spectral_aux={snapshot['use_spectral_aux']} pseudo_mode={snapshot['pseudo_mode']} "
          f"patch={snapshot['patch_size']} pool_alpha={snapshot['pool_alpha_logit']}")
    for warning in warnings:
        print(f"[audit][WARN] {warning}")
    return snapshot



class LookaheadOptimizer(torch.optim.Optimizer):
    """Scheme 1 proxy: flat-minima generalization via Lookahead slow weights."""

    def __init__(self, base_optimizer, k: int = 5, alpha: float = 0.5):
        self.base = base_optimizer
        self.k = max(1, int(k))
        self.alpha = float(alpha)
        self._count = 0
        self._slow = [p.detach().clone() for group in base_optimizer.param_groups for p in group["params"]]
        defaults = {}
        super().__init__(base_optimizer.param_groups, defaults)

    def zero_grad(self, set_to_none: bool = True):
        self.base.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = self.base.step(closure)
        self._count += 1
        if self._count % self.k == 0:
            params = [p for group in self.base.param_groups for p in group["params"]]
            with torch.no_grad():
                for p, slow in zip(params, self._slow):
                    slow.mul_(1.0 - self.alpha).add_(p, alpha=self.alpha)
                    p.copy_(slow)
        return loss


def train(args: argparse.Namespace) -> dict[str, Any]:
    args = apply_ablation_profile(args)
    # Tooling-only loss ablation (does not affect the default configuration).
    # LOSS_ABL="scale_pair,center_pair,source_metric,..." zeroes the matching
    # terms so the same data/seed/config can be compared term by term.
    _loss_drop = {
        part.strip().lower()
        for part in os.environ.get("LOSS_ABL", "").split(",")
        if part.strip()
    }
    if _loss_drop:
        if "source_metric" in _loss_drop:
            args.lambda_source_metric = 0.0
        if "soft_consistency" in _loss_drop:
            args.lambda_soft_consistency = 0.0
        if "cca" in _loss_drop:
            args.lambda_cca = 0.0
        if "coral" in _loss_drop:
            args.lambda_coral = 0.0
        if "lmmd" in _loss_drop:
            args.lambda_lmmd = 0.0
        if "style_supervision" in _loss_drop:
            args.lambda_style_supervision = 0.0
        if "spectral_aux" in _loss_drop:
            args.lambda_spectral_aux = 0.0
        if "style_pair" in _loss_drop:
            args.lambda_style_pair = 0.0
        if "scale_mi" in _loss_drop:
            args.lambda_scale_mi = 0.0
        if "pseudo" in _loss_drop:
            args.lambda_pseudo = 0.0
    # Stage-1 controlled overrides (applied AFTER the ablation profile, so a
    # single environment variable can change exactly one factor).
    _pseudo_override = os.environ.get("PSEUDO_MODE_OVERRIDE", "").strip().lower()
    if _pseudo_override in ("history", "current", "off"):
        args.pseudo_mode = _pseudo_override
        args.use_probability_history = _pseudo_override == "history"
        print(f"[stage1] pseudo_mode override -> {args.pseudo_mode}")
    _normalize_override = os.environ.get("NORMALIZE_MODE_OVERRIDE", "").strip().lower()
    if _normalize_override in ("l2", "median"):
        args._normalize_mode_override = _normalize_override
        print(f"[stage1] normalize_mode override -> {_normalize_override}")
    _amplitude_override = os.environ.get("AMPLITUDE_OVERRIDE", "").strip()
    if _amplitude_override in ("0", "1"):
        args.amplitude_channel = _amplitude_override == "1"
        print(f"[stage1] amplitude_channel override -> {args.amplitude_channel}")
    # Patch-size experiment (docx 3.4 / 4.3). CenterGuidedPooling window is
    # adapted to the patch: 3->1 (centre pixel), 5->3, >=7->5, so the centre
    # descriptor does not degenerate into global average pooling.
    _patch_override = os.environ.get("PATCH_SIZE_OVERRIDE", "").strip()
    if _patch_override:
        patch = int(_patch_override)
        if patch < 3 or patch % 2 != 1:
            raise ValueError("PATCH_SIZE_OVERRIDE must be an odd integer >= 3")
        args.patch_size = patch
        if not os.environ.get("ABL_POOL_CENTER_SIZE"):
            args.pool_center_size = 1 if patch == 3 else min(5, patch)
        print(f"[stage4] patch_size override -> {patch} "
              f"(pool_center_size={args.pool_center_size})")
    if getattr(args, "use_gt_target_mask", False) or float(getattr(args, "target_gt_mix_ratio", 0)) != 0 or args.diagnostic_target_oa:
        raise RuntimeError("v7.1 training forbids all target GT access and in-training OA diagnostics")
    if not getattr(args, "skip_final_evaluation", True):
        raise RuntimeError("v7.1 requires locked independent final evaluation")
    if not 0.0 < float(args.source_budget_train_fraction) <= 1.0:
        raise ValueError("source_budget_train_fraction must be in (0, 1]")
    _epoch_override = os.environ.get("EPOCHS_OVERRIDE", "").strip()
    if _epoch_override:
        args.epochs = int(_epoch_override)
        print(f"[exp] epochs override -> {args.epochs}")
    _spc_env = os.environ.get("SOURCE_SPC", "").strip()
    if _spc_env:
        args.source_samples_per_class = int(_spc_env)
        print(f"[exp] source_samples_per_class override -> {args.source_samples_per_class}")
    for _attr, _env in (("pseudo_min_per_class", "PSEUDO_MIN_PER_CLASS"),
                        ("lambda_cca", "LAMBDA_CCA"),
                        ("lambda_pseudo", "LAMBDA_PSEUDO"),
                        ("refine_epochs", "REFINE_EPOCHS")):
        _val = os.environ.get(_env, "").strip()
        if _val:
            _num = float(_val)
            setattr(args, _attr, _num if _attr.startswith("lambda") else int(_num))
            print(f"[exp] {_attr} override -> {getattr(args, _attr)}")
    set_seed(args.seed, args.deterministic)
    _zero_align = [k for k in ("lambda_cca", "lambda_coral", "lambda_lmmd")
                   if float(getattr(args, k, 0.0)) <= 0.0]
    if _zero_align:
        print("[config][WARN] alignment losses disabled (weight<=0): "
              + ", ".join(_zero_align)
              + " -- datasets/*/config.yaml should set 0.5/0.3/0.3 for the reported setup")
    if not torch.cuda.is_available() and args.gpu >= 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.run_name:
        run_dir = Path(args.save_path) / args.run_name
    else:
        run_dir = (
            Path(args.save_path)
            / f"{args.source_name}_to_{args.target_name}"
            / f"{args.ablation_id}_seed{args.seed}_{timestamp}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit_runtime_config(args, run_dir)

    loaders = build_loaders(args, device)
    diagnostic_target_loader = None  # fail-closed; target GT only in locked evaluation

    if bool(getattr(args, "pseudo_balance_flag", False)):
        print("[config] pseudo balance ON")
    if bool(getattr(args, "disable_prat_flag", False)):
        print("[config] PRAT OFF")
    if bool(getattr(args, "collapse_guard_flag", False)):
        print("[config] collapse guard ON")

    student = DualReliabilityEncoder(
        bands=loaders["bands"],
        num_classes=loaders["num_classes"],
        projection_dim=args.projection_dim,
        projection_norm=args.projection_norm,
        aspp_mode=args.aspp_mode,
        pooling_mode=args.pooling_mode,
        spectral_fusion_mode=args.spectral_fusion_mode,
        amplitude_channel=args.amplitude_channel,
        use_spectral_branch=getattr(args, "use_spectral_branch", True),
        pool_center_size=args.pool_center_size,
        pool_temperature=args.pool_temperature,
        pool_gate_init=tuple(float(v) for v in str(args.pool_gate_init).split(",")),
        pool_residual=args.pool_residual,
        pool_alpha_logit=args.pool_alpha_logit,
        fusion_alpha=args.fusion_alpha,
        fusion_delta=args.fusion_delta,
        fusion_tau_a=args.fusion_tau_a,
        fusion_t_a=args.fusion_t_a,
        fusion_t_w=args.fusion_t_w,
        fusion_w_min=args.fusion_w_min,
        fusion_w_max=args.fusion_w_max,
    ).to(device)
    teacher = copy.deepcopy(student).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    prat = PhaseReliabilityResidualAmplitudeTransfer(
        bands=loaders["bands"],
        patch_size=args.patch_size,
        ema_momentum=args.prat_ema_momentum,
        low_frequency_ratio=args.prat_low_frequency_ratio,
        amplitude_temperature=args.prat_amplitude_temperature,
        energy_temperature=args.prat_energy_temperature,
        delta_clip=args.prat_delta_clip,
        mad_clip=args.prat_reference_mad_clip,
        reference_update_interval=args.prat_reference_update_interval,
        mode=args.prat_mode,
    ).to(device)
    memory = ReliabilityPrototypeMemory(
        num_samples=loaders["target_samples"],
        num_classes=loaders["num_classes"],
        feature_dim=args.projection_dim,
        neighbor_ids=loaders["neighbor_ids"],
        device=device,
        probability_momentum=float(os.environ.get("PROB_MOMENTUM", "0.92")),
        feature_momentum=0.94,
        target_prior_momentum=0.985,
        num_subprototypes=args.cempa_num_subprototypes,
        source_prototype_momentum=0.97,
        target_prototype_update_rate=0.16,
        target_prototype_create_similarity=0.90,
        reliability_threshold=args.reliability_threshold,
        pseudo_confidence=args.pseudo_confidence,
        pseudo_margin=args.pseudo_margin,
        class_cap=args.cempa_class_cap,
        min_age=args.cempa_min_age,
        min_streak=args.cempa_min_streak,
        pseudo_min_per_class=int(getattr(args, "pseudo_min_per_class", 0)),
        use_probability_history=args.use_probability_history,
        use_target_prototypes=args.use_target_prototypes,
        reliability_weighted_prototype_update=args.reliability_weighted_prototype_update,
        adaptive_anchor=args.adaptive_anchor,
        fixed_target_anchor_weight=args.fixed_target_anchor_weight,
        strict_class_balance_strength=float(
            getattr(
                args,
                "strict_class_balance_strength",
                1.0 if bool(getattr(args, "pseudo_balance_flag", False)) else 0.0,
            )
        ),
        collapse_guard=(
            bool(getattr(args, "collapse_guard_flag", False))
        ),
    )

    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if os.environ.get("LOOKAHEAD", "0").strip() == "1":
        optimizer = LookaheadOptimizer(optimizer, k=int(os.environ.get("LOOKAHEAD_K", "5")),
                                       alpha=float(os.environ.get("LOOKAHEAD_ALPHA", "0.5")))
        print("[lookahead] enabled k=5 alpha=0.5")
    scaler = make_grad_scaler(args.amp and device.type == "cuda")
    candidates: list[dict[str, Any]] = []
    log_path = run_dir / "training_log.jsonl"

    print(
        "Standalone dual-reliability UDA ablation | "
        f"id={args.ablation_id} device={device} source={args.source_name} "
        f"target={args.target_name} seed={args.seed}"
    )
    print(f"Ablation definition: {ABLATION_DESCRIPTIONS[args.ablation_id]}")
    if prototype_align_flagment_enabled(args):
        print("[deprecated] prototype_align_flag is ignored (independent prototype alignment loss was removed in v7.3).")
    print(
        f"bands={loaders['bands']} classes={loaders['num_classes']} "
        f"source_samples={loaders['source_samples']} target_samples={loaders['target_samples']}"
    )
    print(
        "Strict unsupervised target training is active: target labels are inaccessible "
        "until the final benchmark step."
    )
    print(
        f"patch={args.patch_size} projection_norm={args.projection_norm} "
        f"band_alignment_scale={loaders['alignment']['mean_abs_scale_delta']:.5f} "
        f"band_alignment_shift={loaders['alignment']['mean_abs_shift_delta']:.5f}"
    )

    alignment_state = {'active_epochs': 0, 'first_epoch': None}
    _tgt_holder = None
    if os.environ.get('CONTINUOUS_TARGET', '0').strip() == '1':
        _tgt_holder = [iter(loaders['target_loader'])]
        print('[A1] continuous target traversal enabled (persistent iterator)')
    start_time = time.time()
    base_pseudo_confidence = float(getattr(args, "pseudo_confidence", memory.pseudo_confidence))
    for epoch in range(1, args.epochs + 1):
        # Plan 6: easy-to-hard pseudo-label confidence curriculum (env gated).
        if os.environ.get("CURRICULUM_CONF", "").strip() == "1":
            warm = max(1, int(os.environ.get("CURRICULUM_WARM", "20")))
            extra = float(os.environ.get("CURRICULUM_EXTRA", "0.03"))
            memory.pseudo_confidence = base_pseudo_confidence + extra * max(0.0, 1.0 - (epoch - 1) / warm)
        if (
            args.pseudo_mode != "off"
            and epoch >= args.pseudo_start_epoch
            and epoch % 20 == 0
            and hasattr(memory, "refresh_clean_mask")
        ):
            memory.refresh_clean_mask()
        if os.environ.get("EMA_SCHEDULE", "1").strip() == "1":
            args.ema_decay = min(0.999, 0.99 + 0.009 * (epoch / max(1, args.epochs)))
        metrics = run_epoch(
            epoch=epoch,
            total_epoch_index=epoch - 1,
            total_schedule_epochs=args.epochs,
            args=args,
            student=student,
            teacher=teacher,
            prat=prat,
            memory=memory,
            source_loader=loaders["source_loader"],
            target_loader=loaders["target_loader"],
            optimizer=optimizer,
            scaler=scaler,
            class_weights=loaders["class_weights"],
            device=device,
            refinement=False,
            alignment_state=alignment_state,
            target_iter_holder=_tgt_holder,
        )
        if epoch in (1, args.epochs):
            family_text = " ".join(
                f"{name}={metrics[name]:.4f}"
                for name in ("L_sup", "L_align", "L_cons", "L_self")
                if name in metrics
            )
            if family_text:
                print("[loss-families] " + family_text)
        if epoch == 1 or epoch % args.log_interval == 0 or epoch == args.epochs:
            elapsed = (time.time() - start_time) / 60.0
            print(
                f"epoch {epoch:03d}/{args.epochs} "
                f"loss={metrics['loss']:.4f} sup={metrics['sup']:.4f} "
                f"pseudo_eff={metrics['pseudo_effective']:.4f} pRamp={metrics['pseudo_ramp']:.2f} "
                f"LMMD={metrics['lmmd']:.4f} CCA={metrics['cca']:.4f} "
                f"maturity={metrics['maturity']:.3f} align_gate={metrics['alignment_scale']:.2f} "
                f"rel={metrics['reliability']:.3f} "
                f"selected={100.0 * metrics['selected']:.1f}% transfer={metrics['transfer']:.4f} "
                f"lr={metrics['lr']:.2e} time={elapsed:.1f}m"
            )

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            final_epoch_protocol = bool(
                getattr(args, "select_final_epoch", False)
            ) or loaders["source_validation_loader"] is None
            if final_epoch_protocol:
                # Literature-aligned protocol: no source validation split, the
                # final epoch is reported. Diagnostics are kept for the log only.
                source_student = 0.0
                source_teacher = 0.0
                score = 0.0
                diagnostics = memory.unsupervised_diagnostics()
            else:
                source_student = evaluate_source(
                    student, loaders["source_validation_loader"], device
                )
                source_teacher = evaluate_source(
                    teacher, loaders["source_validation_loader"], device
                )
                diagnostics = memory.unsupervised_diagnostics()
                target_consistency = target_consistency_score(
                    teacher, loaders["target_fit_loader"], device
                )
                score = label_free_selection_score(
                    source_teacher, diagnostics, metrics["selected"], target_consistency
                )
            record = {
                "epoch": epoch,
                "score": float(score),
                "source_student": float(source_student),
                "source_teacher": float(source_teacher),
                "diagnostics": diagnostics,
                "state": state_dict_to_cpu(teacher),
            }
            candidates.append(record)
            if final_epoch_protocol:
                candidates = [record]
                print(
                    f"  final-epoch protocol: epoch={epoch} "
                    f"reliability={diagnostics['reliability']:.3f} "
                    f"coverage={diagnostics['coverage']:.3f} "
                    f"entropy={diagnostics['entropy']:.3f} "
                    "(no source validation; final epoch reported)"
                )
            else:
                candidates = sorted(
                    candidates, key=lambda item: item["score"], reverse=True
                )[: args.checkpoint_topk]
                print(
                    "  label-free selection: "
                    f"source(student/teacher)={source_student:.2f}/{source_teacher:.2f} "
                    f"score={score:.3f} reliability={diagnostics['reliability']:.3f} "
                    f"coverage={diagnostics['coverage']:.3f} "
                    f"prototype={diagnostics['prototype_coverage']:.3f} "
                    f"entropy={diagnostics['entropy']:.3f} "
                    f"pseudo_peak={diagnostics.get('pseudo_peak', 0.0):.3f} "
                    f"best_epoch={candidates[0]['epoch']}"
                )
            if hasattr(memory, "flip_diagnostics"):
                flip_stats = memory.flip_diagnostics()
                if epoch % 10 == 0 or epoch == args.epochs:
                    print(
                        f"  [flip-diag] valid={flip_stats['n_valid']} "
                        f"mean_flips={flip_stats['mean_flips']:.2f} "
                        f"zero={flip_stats['pct_zero']*100:.1f}% "
                        f"ge3={flip_stats['pct_ge3']*100:.1f}% "
                        f"ge5={flip_stats['pct_ge5']*100:.1f}%"
                    )

            if diagnostic_target_loader is not None:
                diag = evaluate_target(
                    teacher, diagnostic_target_loader, device,
                    num_classes=loaders["num_classes"], use_tta=False,
                )
                print(
                    f"  [diagnostic] REAL target OA={diag['OA']:.2f} "
                    f"AA={diag['AA']:.2f} Kappa={diag['Kappa']:.4f} "
                    f"(epoch {epoch}, NOT used for selection)"
                )
                with log_path.open("a", encoding="utf-8") as dhandle:
                    dhandle.write(json.dumps({
                        "stage": "diagnostic", "epoch": epoch,
                        "diagnostic_target_OA": diag["OA"],
                        "diagnostic_target_AA": diag["AA"],
                        "diagnostic_target_Kappa": diag["Kappa"],
                    }, ensure_ascii=False) + "\n")
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "stage": "main",
                            "epoch": epoch,
                            "metrics": metrics,
                            "source_student": source_student,
                            "source_teacher": source_teacher,
                            "selection_score": score,
                            "diagnostics": diagnostics,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    if not candidates:
        raise RuntimeError("No label-free checkpoint candidate was collected.")
    if args.checkpoint_average > 1:
        selected_state = weighted_average_state_dicts(candidates, args.checkpoint_average)
    else:
        selected_state = copy.deepcopy(candidates[0]["state"])
    student.load_state_dict(selected_state, strict=True)
    teacher.load_state_dict(selected_state, strict=True)
    if bool(getattr(args, "online_slic", False)) or os.environ.get("ONLINE_SLIC", "0").strip() == "1":
        try:
            _run_online_slic_finetune(student, args, device,
                                      loaders["source_loader"].dataset, loaders["target_loader"].dataset)
            teacher.load_state_dict(student.state_dict(), strict=True)
        except Exception as exc:
            print(f"[online-slic] skipped: {exc}")
    base_record = {
        "epoch": 0,
        "score": float(candidates[0]["score"]),
        "source_student": float(candidates[0]["source_teacher"]),
        "source_teacher": float(candidates[0]["source_teacher"]),
        "diagnostics": candidates[0]["diagnostics"],
        "state": copy.deepcopy(selected_state),
    }
    refinement_candidates: list[dict[str, Any]] = [base_record]

    if args.refine_epochs > 0:
        optimizer = AdamW(student.parameters(), lr=args.refine_lr, weight_decay=args.weight_decay)
        scaler = make_grad_scaler(args.amp and device.type == "cuda")
        print("Starting conservative single-model reliability refinement.")
        refinement_start = time.time()
        for refine_epoch in range(1, args.refine_epochs + 1):
            metrics = run_epoch(
                epoch=args.epochs + refine_epoch,
                total_epoch_index=refine_epoch - 1,
                total_schedule_epochs=args.refine_epochs,
                args=args,
                student=student,
                teacher=teacher,
                prat=prat,
                memory=memory,
                source_loader=loaders["source_loader"],
                target_loader=loaders["target_loader"],
                optimizer=optimizer,
                scaler=scaler,
                class_weights=loaders["class_weights"],
                device=device,
                refinement=True,
                alignment_state=alignment_state,
                target_iter_holder=_tgt_holder,
            )
            if refine_epoch == 1 or refine_epoch % args.log_interval == 0 or refine_epoch == args.refine_epochs:
                elapsed = (time.time() - refinement_start) / 60.0
                print(
                    f"refine {refine_epoch:03d}/{args.refine_epochs} "
                    f"loss={metrics['loss']:.4f} pseudo_eff={metrics['pseudo_effective']:.4f} "
                    f"rel={metrics['reliability']:.3f} "
                    f"selected={100.0 * metrics['selected']:.1f}% lr={metrics['lr']:.2e} "
                    f"time={elapsed:.1f}m"
                )
            if refine_epoch % args.eval_interval == 0 or refine_epoch == args.refine_epochs:
                _val_loader = loaders["source_validation_loader"]
                if _val_loader is None:
                    source_teacher = 0.0
                    source_student = 0.0
                else:
                    source_teacher = evaluate_source(teacher, _val_loader, device)
                    source_student = evaluate_source(student, _val_loader, device)
                diagnostics = memory.unsupervised_diagnostics()
                target_consistency = target_consistency_score(
                    teacher, loaders["target_fit_loader"], device
                )
                score = label_free_selection_score(
                    source_teacher, diagnostics, metrics["selected"], target_consistency
                )
                refinement_candidates.append(
                    {
                        "epoch": refine_epoch,
                        "score": float(score),
                        "source_student": float(source_student),
                        "source_teacher": float(source_teacher),
                        "diagnostics": diagnostics,
                        "state": state_dict_to_cpu(teacher),
                    }
                )
                refinement_candidates = sorted(
                    refinement_candidates, key=lambda item: item["score"], reverse=True
                )[: args.checkpoint_topk]
                print(
                    "  refinement selection: "
                    f"source={source_teacher:.2f} score={score:.3f} "
                    f"reliability={diagnostics['reliability']:.3f} "
                    f"coverage={diagnostics['coverage']:.3f} "
                    f"entropy={diagnostics['entropy']:.3f} "
                    f"best_refine_epoch={refinement_candidates[0]['epoch']}"
                )
    else:
        print("Reliability refinement is disabled to avoid late pseudo-label drift.")

    final_record = refinement_candidates[0]
    teacher.load_state_dict(final_record["state"], strict=True)
    teacher.eval()
    checkpoint_path = run_dir / "selected_model.pt"
    torch.save(
        {
            "model": state_dict_to_cpu(teacher),
            "prat": {name: tensor.detach().cpu() for name, tensor in prat.state_dict().items()},
            "prototype_summary": {
                "target_prior": memory.target_prior.detach().cpu(),
                "source_prototypes": memory.source_prototypes.detach().cpu(),
                "source_valid": memory.source_valid.detach().cpu(),
                "target_prototypes": memory.target_prototypes.detach().cpu(),
                "target_valid": memory.target_valid.detach().cpu(),
            },
            "args": vars(args),
            "selection": {
                "main_best_epoch": int(candidates[0]["epoch"]),
                "refinement_best_epoch": int(final_record["epoch"]),
                "score": float(final_record["score"]),
                "source_validation_accuracy": float(final_record["source_teacher"]),
                "unsupervised_diagnostics": final_record["diagnostics"],
            },
        },
        checkpoint_path,
    )

    result: dict[str, Any] = {
        "source": args.source_name,
        "target": args.target_name,
        "seed": args.seed,
        "ablation_id": args.ablation_id,
        "ablation_description": ABLATION_DESCRIPTIONS[args.ablation_id],
        "strict_unsupervised": True,
        "selected_checkpoint": str(checkpoint_path),
        "selection": {
            "main_best_epoch": int(candidates[0]["epoch"]),
            "refinement_best_epoch": int(final_record["epoch"]),
            "score": float(final_record["score"]),
            "source_validation_accuracy": float(final_record["source_teacher"]),
            "unsupervised_diagnostics": final_record["diagnostics"],
        },
        "band_alignment": loaders["alignment"],
    }

    if not args.skip_final_evaluation:
        print("Target ground truth is now loaded for the final benchmark only.")
        target_evaluation_loader = build_target_evaluation_loader(args, loaders["target_image"])
        target_metrics = evaluate_target(
            teacher,
            target_evaluation_loader,
            device,
            num_classes=loaders["num_classes"],
            use_tta=args.final_tta,
        )
        result["target_metrics"] = target_metrics
        print("Final target benchmark")
        print(np.asarray(target_metrics["confusion_matrix"], dtype=np.int64))
        print(
            f"OA={target_metrics['OA']:.2f} AA={target_metrics['AA']:.2f} "
            f"Kappa={target_metrics['Kappa']:.4f}"
        )
    else:
        print("Final target benchmark was skipped; target ground truth was never opened.")

    (run_dir / "final_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"checkpoint={checkpoint_path}")
    return result


def main() -> None:
    args = build_parser().parse_args()
    if getattr(args, "config", ""):
        args = load_config_into_args(args, args.config)
    train(args)


if __name__ == "__main__":
    main()
