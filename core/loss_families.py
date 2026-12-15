"""Four loss families (paper-level formulation).

The training objective of RMPDA-Net is organised into four named loss functions::

    L = L_sup + lambda_1 * L_align + lambda_2 * L_cons + lambda_3 * L_self

Each family is a weighted sum of sub-terms.  The numerical objective is the
same as the 11 individual terms used by the trainer (plus the optional
spectral-teacher distillation term when distillation is enabled); this module only provides
the family-level view used for reporting/ablation, so it does not change the
optimisation order (and therefore not the accuracy).

    L_sup   (multi-view supervision) : source CE + RGRAT styled CE + spectral aux CE
    L_align (class-conditional align) : CCC + source metric + CORAL
                                    + reliability-weighted class-mean matching
                                      (linear-kernel MMD form; not DSAN multi-kernel RW-CMM)
    L_cons  (consistency regulariser) : style pair (composite) + scale MI + teacher soft (v7.3)
    L_self  (self-training)           : weighted pseudo-label CE
"""
from __future__ import annotations

from typing import Mapping

import torch

FAMILY_MEMBERS: dict[str, tuple[str, ...]] = {
    "L_sup": ("source_ce", "rgrat_styled_ce", "spectral_aux_ce"),
    "L_align": ("ccc", "source_metric", "coral", "rwcmm"),
    "L_cons": ("style_pair", "scale_mi", "teacher_soft"),
    "L_self": ("pseudo_ce",),
}



def family_totals(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Aggregate weighted sub-terms into the four loss families."""
    totals: dict[str, torch.Tensor] = {}
    for family, members in FAMILY_MEMBERS.items():
        available = [values[name] for name in members if name in values]
        if not available:
            continue
        total = available[0]
        for item in available[1:]:
            total = total + item
        totals[family] = total
    return totals


