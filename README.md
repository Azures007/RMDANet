# RMPDA-Net

Reliability-Guided Multi-Prototype Domain Adaptation Network for hyperspectral
image classification.  Target labels are never used in training, pseudo-labeling
or inference: all predictions are made first, and target GT is opened only
afterwards to compute OA/AA/Kappa.  Hyperparameters were selected during
development while observing target OA — this test-set selection bias is
disclosed in the Protocol section below.

## Main results (single model, 200 source labels per class; mean ± std over seeds)

| Dataset | Setting | OA | AA |
|---|---|---:|---:|
| Pavia | patch 5, 100 epochs, spectral-expert distillation (19-seed mean) | **88.81 ± 0.60** | 87.31 |
| Houston | patch 7, 50 epochs, no distillation (8-seed mean) | **80.05** | — |
| HyRANK | patch 5, 50 epochs, history, no distillation (3-seed mean) | **62.66 ± 2.14** | 64.19 |

## Modules

| Module | Code |
|---|---|
| RGRAT (reliability-guided residual amplitude transfer) | `core/rgrat.py` |
| DRSE (dual-branch reliability-aware spectral-spatial encoder) | `core/model.py` `DualReliabilityEncoder` |
| RMPM (multi-subprototype memory + single-anchor aggregation) | `core/memory.py` `ReliabilityPrototypeMemory` |
| RCGP (residual center-guided pooling) | `core/model.py` `CenterGuidedPooling` |
| SS-MASPP (scale-selective micro atrous spatial pyramid) | `core/model.py` `ScaleSelectiveMicroASPP` |
| CSSE (center spectral-shape encoder) | `core/model.py` `CenterSpectralShapeEncoder` |
| CARF (confidence-agreement-guided representation fusion) | `core/model.py` `CARF` |

Losses: CCC (Class-Conditional Contrastive), RW-CMM (reliability-weighted
class-mean matching), source metric, CORAL, style pair, scale MI, teacher soft,
pseudo CE.

## Install

```bash
pip install -r requirements.txt
```

PyTorch with CUDA is expected (developed on RTX 4090, torch 2.8).

## Data layout

```
<Pavia_dir>/{paviaU.mat, paviaU_7gt.mat, paviaC.mat, paviaC_7gt.mat}
<Houston_dir>/{Houston13.mat, Houston13_7gt.mat, Houston18.mat, Houston18_7gt.mat}
<HyRANK_dir>/{Dioni.mat, Dioni_12gt.mat, Loukia.mat, Loukia_12gt.mat}
```

Each `datasets/<name>/config.yaml` defines bands, classes, patch size, loss
weights and the pseudo-label path.

## Train + evaluate

```bash
export PAV_PATH=/path/to/Pavia
bash run_pavia_200.sh 1241

export HOU_PATH=/path/to/Houston
bash run_houston_200.sh 1249

export HYR_PATH=/path/to/HyRANK
bash run_hyrank_200.sh 1239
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
the EMA/student/strong-view agreement holds, and the spatial veto does not
fire.  The unified reliability (geometric mean of confidence score, view
agreement and spatial agreement) is used to rank samples in the class-balanced
quota, not as an additional hard threshold.  The stable set is
then further reduced by a clean mask, a class-balanced top-k quota, the
weak-class quota and the optional collapse guard.

`reliability_threshold` is not a hard selection gate either: it is read by the
maturity statistic (and the weak-class quota floor).  `rmpm_min_age` /
`rmpm_min_streak` are read only by the maturity statistic.  `pseudo_margin` is used only by the
weak-class quota rescue (at 0.5x its value), which is disabled while
`pseudo_min_per_class: 0`.  Since
`align_maturity_gate` is false in all released configs, the maturity statistic
does not gate pseudo-labeling either.

## Prototype memory: multi-subprototype memory + single-anchor aggregation

- RMPM stores several target sub-prototypes per class (**multi-subprototype
  memory**) and aggregates them into **one class anchor** (single-anchor
  aggregation), weighted by support/reliability/stability.
- The anchor is used as **agreement-gated enhancement**: it sharpens
  predictions that already agree with the classifier; it does **not** correct
  disagreeing predictions.
- `target_stability` is a smoothed **prototype-drift indicator**; with a low
  update rate a slot can look stable simply because it moves little.
- Sub-prototypes are updated **online per sample**, so results depend on sample
  order and seed; reported numbers are multi-seed means.
- `rmpm=0` removes **pseudo-label supervision** (memory state may still update,
  but its labels are not used).  RW-CMM / CCC are separate losses and remain
  active in that ablation.
- `age` / `streak` are recorded for the maturity statistic only; they are not a
  hard selection gate.

## Protocol and disclosures

- Training, pseudo labels, prototype updates and the teacher never read target
  ground truth.  Evaluation predicts every image-valid pixel first and only then
  opens target GT to compute OA/AA/Kappa.
- **Hyperparameters were selected during development while observing target
  OA** (patch size, epochs, pseudo-label path, loss weights).  This is a
  test-set selection bias: the reported numbers are not from a blind, fully
  pre-registered configuration.
- The Pavia teacher is trained on source labels only; the target image is used
  as an unlabeled input (transductive), and the teacher is discarded at
  inference.  Houston and HyRANK use no teacher.
- Adaptive Gaussian smoothing uses `extent = gsd_m * patch` and
  `sigma = clip(round((60 - extent) / 20), 0, 3)`; the constants were fixed
  while observing target OA.
- `cleanlab` (pinned in `requirements.txt`) filters noisy pseudo-labels;
  set `CLEANLAB=0` to disable it (numbers may change slightly).
- `baselines/` are compact re-implementations of the compared methods, not the
  authors' official code.
- CCC = Class-Conditional Contrastive alignment (not canonical correlation);
  RW-CMM = reliability-weighted class-mean matching (linear-kernel form, not
  DSAN multi-kernel LMMD).

## Reproduction environment

- Python 3.12, PyTorch 2.8.0+cu128 (see `requirements.txt` for the tested range).
- `cleanlab==1.0.1` was installed in the reported runs; it removes very few
  pseudo-labelled samples (logged as `[cleanlab] ... newly_removed`).  Pin this
  version, or set `CLEANLAB=0` and expect slightly different numbers.
- Datasets are not shipped: Pavia (PaviaU→PaviaC), Houston (13→18) and HyRANK
  (Dioni→Loukia) are public; see the data-file names above.
- `tests/` requires torch and the datasets for the protocol-guard tests.

## Hyperparameters selected on target OA

| Setting | Selected by |
|---|---|
| patch size (5/7) and epochs (50/100) | target OA |
| pseudo-label path (history) | target OA |
| loss weights (CCC/CORAL/RW-CMM/scale-MI/...) | target OA |
| distillation weight (Pavia) | target OA |
| adaptive-smoothing constants (60/20/clip 3) | target OA |

This is a test-set selection bias; it is disclosed here rather than removed,
because the reported numbers were produced with these choices.

## Layout

```
ablate_4rows.py            training/eval entry (module switches, profiles)
core/                      model, data, memory, losses, RGRAT, trainer
datasets/*/config.yaml     per-dataset settings
scripts/                   locked evaluator, spectral teacher builder
baselines/                 comparison methods (simplified re-implementations)
tests/                     protocol and unit tests
run_*_200.sh               one-command reproduction
```
