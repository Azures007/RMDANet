# Terminology: CCC and LMMD

This note fixes two names that do **not** match the standard methods of the
same acronym.  Code comments, papers and reports should follow it.

## CCC = Class-Conditional Contrastive alignment

| Item | Value |
|---|---|
| What the code does | For each source class, builds a soft target prototype from softmax similarity to source prototypes; pulls the matching pair together and pushes the most similar wrong-class prototype away; loss = `softplus(neg - pos + 0.3)` |
| Correct name | **CCC (Class-Conditional Contrastive Alignment)** |
| Legacy name in code | `cca` / `lambda_cca` / `cca_start_epoch` / `cca_temperature` |
| NOT | Canonical Correlation Analysis |
| CLI compatibility | `--lambda_ccc` is now the preferred flag; `--lambda_cca` still works (same destination, same value) |

## LMMD = reliability-weighted class-conditional mean matching

| Item | Value |
|---|---|
| What the code does | Per class: source mean vs reliability-and-stable-mask weighted target mean, squared L2 distance, averaged over classes with enough support |
| Correct description | Reliability-weighted class-conditional **mean matching** (a linear-kernel MMD form) |
| NOT | DSAN's multi-kernel LMMD (no kernel functions, no multi-kernel weighting) |

If a paper writes "we adopt DSAN's LMMD" together with a multi-kernel MMD
formula, the formula does not match this repository.  Either describe the
linear-kernel reliability-weighted form, or implement multi-kernel MMD.

## Compatibility note

Internal config keys (`lambda_cca`, `cca_*`) and the argparse destination
`lambda_cca` are kept unchanged so that existing configs and checkpoints
reproduce exactly the same numbers.  Only user-facing names/comments and the
loss-family telemetry key use `ccc`.
