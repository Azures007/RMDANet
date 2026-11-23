#!/usr/bin/env python3
"""Combined ablation for the clean v7.0 build.

Presets (--row).  ``full`` must equal the released final configuration:
  base      prat0 pool=gap    fusion=off          rtml0
  drse      prat0 pool=guided fusion=off          rtml0  (legacy row: keeps the
                                                        historical fusion=off)
  rftm      prat1 pool=gap    fusion=off          rtml0
  drse_rftm prat1 pool=guided fusion=off          rtml0  (legacy row)
  full      prat1 pool=guided fusion=bidirectional rtml1 (released final model)

Arbitrary combination (--tag NAME --prat 0/1 --pool guided/gap
                        --fusion reliable/bidirectional/off --rtml 0/1)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "core"))
import trainer

DATASET_DIR = {"pavia": "Pavia", "houston": "Houston", "hyrank": "HyRANK",
               "yrd": "YRD_extract/YRD", "shanghai_hangzhou": "Shanghai_Hangzhou"}
PAVIA_DATA = os.environ.get(
    "PAVIA_DATA_ROOT",
    "/root/autodl-tmp/Test_1/PTMDA-Net_ReliabilityCore_Final_Standalone/Datasets",
)

ROWS = {
    "base":      dict(prat=0, pool="gap",    fusion="off", rtml=0),
    "drseoff":   dict(prat=0, pool="gap",    fusion="off", rtml=0, drse=0),
    "drse":      dict(prat=0, pool="guided", fusion="off", rtml=0),
    "rftm":      dict(prat=1, pool="gap",    fusion="off", rtml=0),
    "drse_rftm": dict(prat=1, pool="guided", fusion="off", rtml=0),
    "full":      dict(prat=1, pool="guided", fusion="bidirectional", rtml=1),
}

_orig_apply = trainer.apply_ablation_profile


def apply_ablate(args):
    args.ablation_id = "full"
    # Capture config-declared pseudo path BEFORE the profile defaults overwrite it.
    _cfg_pseudo = getattr(args, "pseudo_mode", None)
    args = _orig_apply(args)
    row = args._ablate_cfg

    args.use_prat = bool(row["prat"])

    # DRSE as a whole: False removes the spectral branch + reliability fusion
    # (single-branch baseline); True keeps the dual-branch encoder.
    args.use_spectral_branch = bool(row.get("drse", 1))
    if not args.use_spectral_branch:
        args.spectral_fusion_mode = "off"
        args.use_spectral_aux = False

    if row["pool"] == "guided":
        args.pooling_mode = "guided"
    else:
        args.pooling_mode = "gap"

    # RCGP (Residual Center-Guided Pooling): center window comes from the
    # dataset config; BEST_PROFILES may override it for the reported runs.
    args.pool_center_size = int(getattr(args, "pool_center_size", 5))
    args.pool_temperature = 0.30
    args.pool_gate_init = "0.6,0.3,0.1"
    args.pool_residual = True

    if row["fusion"] in ("reliable", "bidirectional"):
        args.spectral_fusion_mode = row["fusion"]
        args.use_spectral_aux = True
    else:
        args.spectral_fusion_mode = "off"
        args.use_spectral_aux = False

    if row["rtml"]:
        if row.get("history") is not None:
            _pseudo = "history"
        elif _cfg_pseudo in {"history", "off"}:
            _pseudo = _cfg_pseudo
        else:
            _pseudo = "history"
        args.pseudo_mode = _pseudo
        args.use_probability_history = _pseudo == "history"
        args.use_prototype_veto = True
        args.use_target_prototypes = True
        args.reliability_weighted_prototype_update = True
        args.adaptive_anchor = True
        # optional fine-grained overrides (rows created with --tag)
        if row.get("proto") is not None:
            args.use_target_prototypes = bool(row["proto"])
            args.use_prototype_veto = bool(row["proto"])
            args.reliability_weighted_prototype_update = bool(row["proto"])
        if row.get("history") is not None and not int(row["history"]):
            args.pseudo_mode = "history"
            args.use_probability_history = True
    else:
        # RTML off: no pseudo-label supervision at all (memory may still update,
        # but its labels are never used in the loss).
        args.pseudo_mode = "history"
        args.use_probability_history = False
        args.lambda_pseudo = 0.0
        args.lambda_soft_consistency = 0.0
        args.use_prototype_veto = False
        args.use_target_prototypes = False
        args.reliability_weighted_prototype_update = False
        args.adaptive_anchor = False
    return args


trainer.apply_ablation_profile = apply_ablate


def main():
    p = trainer.build_parser()
    p.add_argument("--row", choices=sorted(ROWS))
    p.add_argument("--tag", default=None, help="custom run name; requires explicit switches")
    p.add_argument("--abl-drse", type=int, choices=[0, 1],
                   help="0 = single-branch (spectral branch + fusion removed); 1 = dual-branch DRSE")
    p.add_argument("--abl-prat", type=int, choices=[0, 1])
    p.add_argument("--abl-pool", choices=["guided", "gap"])
    p.add_argument("--abl-fusion", choices=["reliable", "off", "bidirectional"])
    p.add_argument("--abl-rtml", type=int, choices=[0, 1])
    p.add_argument("--abl-proto", type=int, choices=[0, 1])
    p.add_argument("--abl-history", type=int, choices=[0, 1])
    p.add_argument("--dataset", choices=sorted(DATASET_DIR), required=True)
    p.add_argument("--data-root", default=os.environ.get("DATASETS_ROOT", "/root/autodl-tmp/Datasets"))
    p.add_argument("--out-root", default=str(ROOT / "results_ablation_clean"))
    a = p.parse_args()

    if a.tag:
        missing = [n for n, v in (("prat", a.abl_prat), ("pool", a.abl_pool),
                                  ("fusion", a.abl_fusion), ("rtml", a.abl_rtml)) if v is None]
        if missing:
            raise SystemExit(f"--tag requires explicit: {', '.join('--' + m for m in missing)}")
        cfg = dict(prat=a.abl_prat, pool=a.abl_pool, fusion=a.abl_fusion, rtml=a.abl_rtml,
                   drse=(1 if a.abl_drse is None else a.abl_drse),
                   proto=a.abl_proto, history=a.abl_history)
        run_name = a.tag
    else:
        if not a.row:
            raise SystemExit("provide --row preset or --tag with explicit switches")
        cfg = ROWS[a.row]
        run_name = a.row

    cfg_name = getattr(a, "config", None) or "config.yaml"
    a = trainer.load_config_into_args(a, str(ROOT / "datasets" / a.dataset / cfg_name))
    env_roots = {
        "pavia": os.environ.get("PAV_PATH") or os.environ.get("PAVIA_DATA_ROOT"),
        "houston": os.environ.get("HOU_PATH") or os.environ.get("HOUSTON_DATA_ROOT"),
        "hyrank": os.environ.get("HYR_PATH") or os.environ.get("HYRANK_DATA_ROOT"),
    }
    _env_root = env_roots.get(a.dataset)
    if _env_root:
        a.data_path = str(Path(_env_root))
    else:
        a.data_path = str(Path(a.data_root) / DATASET_DIR[a.dataset])
    if not Path(a.data_path).exists():
        raise FileNotFoundError(
            f"data path for {a.dataset} not found: {a.data_path} "
            f"(set PAV_PATH/HOU_PATH/HYR_PATH or --data-root)"
        )
    print(f"[data] dataset={a.dataset} path={a.data_path}")
    a.save_path = str(Path(a.out_root) / a.dataset)
    a.run_name = f"{run_name}_seed{a.seed}"
    a.skip_final_evaluation = True
    a._ablate_cfg = cfg
    print(f"[ablate] {a.dataset} cfg={cfg} data={a.data_path} run={a.run_name}")
    trainer.train(a)


if __name__ == "__main__":
    main()

