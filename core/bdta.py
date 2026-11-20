"""Boundary-Aware Density-Adaptive Topology Alignment (BDTA) — experimental loss.

Design (minimal, training-time):
  * Build a dense *feature-space* kNN graph from the target student features to
    the running target memory (memory features / probabilities / reliability).
    (Spatial neighbourhoods are too sparse on Pavia: 3.8% pool density.)
  * Gate edges by: feature cosine^gamma, teacher-probability agreement and the
    neighbour's reliability.
  * Boundary / low-reliability samples are EXCLUDED from the pulling term
    (class-boundary protection): boundary pixels must not be forced onto class
    prototypes.
  * A small repulsion term separates high-similarity neighbours whose
    pseudo-labels disagree (margin-style class-boundary separation).

All gates (probabilities, memory content, boundary masks) are detached: only the
student target features receive gradients.

The module is opt-in: trainers call it only when BDTA_W > 0, so the default
11-term objective is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def normalized_entropy(prob: torch.Tensor) -> torch.Tensor:
    num_classes = prob.size(1)
    denom = torch.log(prob.new_tensor(float(max(num_classes, 2))))
    return -(prob * prob.clamp_min(1e-8).log()).sum(1) / denom


def compute_bdta_loss(
    target_features: torch.Tensor,
    teacher_probability: torch.Tensor,
    memory,
    k: int = 8,
    gamma: float = 2.0,
    margin: float = 0.6,
    boundary_confidence: float = 0.90,
    boundary_margin: float = 0.20,
    repulsion_weight: float = 0.5,
) -> torch.Tensor:
    """Return the BDTA scalar loss (0.0 when no usable graph exists)."""
    if target_features is None or teacher_probability is None:
        return torch.tensor(0.0)

    p = teacher_probability.detach().float()
    if p.dim() != 2 or p.size(0) != target_features.size(0):
        return torch.tensor(0.0)
    p = p.clamp_min(1e-8)
    p = p / p.sum(1, keepdim=True)

    device = target_features.device
    f = F.normalize(target_features.float(), dim=1)  # gradients flow here

    confidence = p.max(1).values
    top2 = torch.topk(p, k=min(2, p.size(1)), dim=1).values
    margin_value = top2[:, 0] - top2[:, -1]
    reliability = (1.0 - normalized_entropy(p)).clamp(0.0, 1.0)
    boundary = (confidence < boundary_confidence) | (margin_value < boundary_margin)
    usable = (~boundary) & (reliability > 0.0)

    memory_features = getattr(memory, "feature_memory", None)
    memory_prob = getattr(memory, "prob_memory", None)
    memory_valid = getattr(memory, "valid", None)
    if memory_features is None or memory_prob is None or memory_valid is None:
        return torch.tensor(0.0)

    valid = memory_valid.to(device)
    if int(valid.sum()) < 2:
        return torch.tensor(0.0)

    mem_feat = memory_features.detach().float()
    if mem_feat.device != device:
        mem_feat = mem_feat.to(device)
    mem_feat = F.normalize(mem_feat, dim=1)
    mem_prob = memory_prob.detach().float()
    if mem_prob.device != device:
        mem_prob = mem_prob.to(device)
    mem_prob = mem_prob.clamp_min(1e-8)
    mem_prob = mem_prob / mem_prob.sum(1, keepdim=True)
    mem_labels = mem_prob.argmax(1)

    mem_reliability = getattr(memory, "reliability_memory", None)
    if mem_reliability is None:
        mem_rel = torch.ones(mem_prob.size(0), device=device)
    else:
        mem_rel = mem_reliability.detach().float()
        if mem_rel.device != device:
            mem_rel = mem_rel.to(device)
        mem_rel = mem_rel.clamp(0.0, 1.0)

    similarity = f @ mem_feat.t()  # [B, N], grad through f
    similarity = similarity.masked_fill(~valid.unsqueeze(0), -2.0)
    num_valid = int(valid.sum())
    kk = max(1, min(int(k), num_valid))
    top = torch.topk(similarity, k=kk, dim=1)
    edge_sim = top.values.clamp(-1.0, 1.0)
    edge_index = top.indices

    neighbour_prob = mem_prob[edge_index]
    neighbour_rel = mem_rel[edge_index]
    label_agreement = (mem_labels[edge_index] == p.argmax(1).unsqueeze(1)).float()
    prob_agreement = (neighbour_prob * p.unsqueeze(1)).sum(-1).clamp(0.0, 1.0)

    weight = (
        edge_sim.clamp_min(0.0) ** gamma
        * (0.5 + 0.5 * prob_agreement)
        * (0.5 + 0.5 * neighbour_rel)
        * (0.5 + 0.5 * label_agreement)
    )
    gate = (usable & (reliability > 0.2)).float().unsqueeze(1)
    weight = weight * gate
    denom = weight.sum().clamp_min(1e-8)

    pull = (weight * (1.0 - edge_sim)).sum() / denom
    repulsion = (
        ((1.0 - label_agreement) * weight * (edge_sim - margin).clamp_min(0.0)).sum()
        / denom
    )
    return pull + float(repulsion_weight) * repulsion
