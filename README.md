# RMPDA-Net

Reliability-Guided Multi-Prototype Domain Adaptation Network for hyperspectral
image classification.  Target labels are never used in training, pseudo-labeling
or inference: all predictions are made first, and target GT is opened only
afterwards to compute OA/AA/Kappa.  Hyperparameters were selected during
development while observing target OA — this test-set selection bias is
disclosed in `docs/HYPERPARAM_SELECTION.md`.

## Main results (single model, 200 source labels per class)

| Dataset | Setting | OA | AA |
|---|---|---:|---:|
| Pavia | patch 5, 100 epochs, spectral-expert distillation, 19 seeds | **88.81 ± 0.60** | 87.31 |
| Houston | patch 7, 50 epochs, no distillation, 8 seeds | **80.05** | — |
| HyRANK | patch 5, 50 epochs, history, no distillation, 3 seeds | **62.66 ± 2.14** | 64.19 |

Reported best single seeds: Pavia 89.70 (seed 1269, seeds 1237-1273), Houston 80.88 (seed 1249),
HyRANK 64.97 (seed 1239).  All numbers are single-model; no test-time ensemble.

### Budget variants (different source-label budget, not directly comparable)

| Dataset | Setting | OA | AA |
|---|---|---:|---:|
| Pavia | patch 5, 100 epochs, 10% source labels + distillation, 3 seeds | **90.05 ± 0.15** | 87.96 |
| Pavia | patch 5, 100 epochs, 20% source labels + distillation, 3 seeds | 89.82 | — |

## Modules

| Module | Code |
|---|---|
| PRAT (phase-reliability-guided amplitude transfer) | `core/prat.py` |
| DRSE (dual-branch reliability-aware spectral-spatial encoder) | `core/model.py` `DualReliabilityEncoder` |
| RMPM (reliability-guided multi-prototype memory) | `core/memory.py` `ReliabilityPrototypeMemory` |
| RCGP (residual center-guided pooling) | `core/model.py` `CenterGuidedPooling` |
| SS-MASPP (scale-selective micro atrous spatial pyramid) | `core/model.py` `ScaleSelectiveMicroASPP` |
| CSSE (center spectral-shape encoder) | `core/model.py` `CenterSpectralShapeEncoder` |
| CARF (confidence-agreement-guided representation fusion) | `core/model.py` `CARF` |

Losses: CCC (Class-Conditional Contrastive), RW-CMM (reliability-weighted
class-mean matching), source metric, CORAL, style pair, scale MI, teacher soft,
pseudo CE — see `docs/TERMINOLOGY.md`.

## Install

```bash
pip install -r requirements.txt
```

PyTorch with CUDA is expected (developed on RTX 4090, torch 2.8).

## Data layout

```
<Pavia_dir>/{data.mat, gt.mat}
<Houston_dir>/{data.mat, gt.mat}
<HyRANK_dir>/{data.mat, gt.mat}
```

Each `datasets/<name>/config.yaml` defines bands, classes, patch size, loss
weights and the pseudo-label path.

## Train + evaluate

```bash
export PAV_PATH=/path/to/Pavia
bash run_pavia_200.sh 1241          # -> OA 89.61 (19-seed mean 88.81)

export HOU_PATH=/path/to/Houston
bash run_houston_200.sh 1249        # -> OA 80.88

export HYR_PATH=/path/to/HyRANK
bash run_hyrank_200.sh 1239         # -> OA 64.97 (3-seed mean 62.66)
```

Each script runs the dataset profile (`PAVIA_BEST` / `HOUSTON_BEST` /
`HYRANK_BEST`), trains with `ablate_4rows.py`, then evaluates with
`scripts/final_eval_locked.py --sliding --confirm-final-eval`.

Pavia uses an offline spectral teacher (`scripts/make_distill_teacher.py`,
trained only on source labels, same 200/class budget, discarded at inference).
Houston and HyRANK do not use distillation.

Source budget variants: `--source_pct 0.1` / `--source_pct 0.2` (per-class
fraction, overrides the fixed 200/class budget).

## Pseudo-label selection (what the code actually does)

A target sample becomes a pseudo-label only if, in the current epoch:
its EMA-teacher probability (blended with the cross-epoch memory) passes the
per-class confidence threshold derived from the running target prior,
its unified reliability — the geometric mean of confidence score, EMA/student/
strong-view agreement and spatial-neighbourhood agreement — passes the
reliability threshold, and the spatial veto does not fire.  The stable set is
then further reduced by a clean mask, a class-balanced top-k quota, the
weak-class quota and the optional collapse guard.

`rmpm_min_age` / `rmpm_min_streak` do **not** gate the main selection: they are
used only by the maturity statistic and the collapse guard.  `pseudo_margin`
likewise enters only the collapse guard (at 0.5x its value).  Since
`align_maturity_gate` is false in all released configs, the maturity statistic
does not gate pseudo-labeling either.

## Protocol and disclosures

- Training, pseudo labels, prototype updates and the teacher never touch
  target ground truth; evaluation reads it only after all predictions exist.
- Hyperparameters (patch size, epochs, pseudo-label path, loss weights,
  smoothing constants) were selected during development while observing target
  OA.  This is a test-set selection bias and is disclosed in
  `docs/HYPERPARAM_SELECTION.md`; `docs/PROTOCOL_AUDIT.md` lists the runtime
  guarantees, and `docs/TERMINOLOGY.md` fixes the naming of CCC / class-mean
  matching.

## Layout

```
ablate_4rows.py            training/eval entry (module switches, profiles)
core/                      model, data, memory, losses, PRAT, trainer
datasets/*/config.yaml     per-dataset settings
scripts/                   locked evaluator, spectral teacher builder
baselines/                 comparison methods (simplified re-implementations)
tests/                     protocol and unit tests
run_*_200.sh               one-command reproduction
```
