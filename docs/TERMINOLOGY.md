# Terminology

Two names in this codebase map to non-standard formulations; they are used
consistently in code, configs, logs and the paper.

## CCC = Class-Conditional Contrastive alignment

- Implementation: `core/memory.py` `class_conditional_alignment()`.
- Per source class it builds a soft target prototype from softmax similarity to
  source prototypes, pulls the matching pair together and pushes the most
  similar wrong-class prototype away: `softplus(neg - pos + 0.3)`.
- Not Canonical Correlation Analysis.

Naming used everywhere (no aliases are kept):

| Item | Value |
|---|---|
| CLI | `--lambda_ccc`, `--ccc_start_epoch`, `--ccc_warm_epochs`, `--ccc_temperature` |
| Config keys | `lambda_ccc`, `ccc_start_epoch`, `ccc_warm_epochs`, `ccc_temperature` |
| Telemetry/log keys | `ccc` |

## RW-CMM = Reliability-Weighted Class-mean Matching

- Implementation: `core/v71_controls.py` `reliability_rwcmm()`.
- Per class: squared L2 distance between the source mean and the
  reliability-and-stable-mask weighted target mean; averaged over classes with
  enough support.
- This is a **linear-kernel** class-conditional mean matching, not DSAN's
  multi-kernel Local Maximum Mean Discrepancy.
- A paper must not call it "DSAN's LMMD" nor present a multi-kernel MMD formula.

Naming used everywhere (no aliases are kept):

| Item | Value |
|---|---|
| CLI | `--lambda_rwcmm`, `--rwcmm_start_epoch`, `--rwcmm_warm_epochs`, `--rwcmm_min_samples` |
| Config keys | same names |
| Telemetry/log keys | `rwcmm`, `rwcmm_scale` |
