"""
loss_function.py

Implementations of weighted binary cross-entropy (WBCE) and non-negative Positive-Unlabeled (nnPU) loss.

nnPU is derived from https://arxiv.org/abs/1703.00593.
"""
import torch
import torch.nn.functional as F
from torch import Tensor


def weighted_bce_loss(logits: Tensor, observed: Tensor, zero_weight: float = 0.5) -> Tensor:
    """
    logits:     (batch_size, n_labels), raw model scores
    observed:   (batch_size, n_labels), recorded labels containing 0s and 1s
    zero_weight: weight for recorded zeros, with recorded positives weighted at 1

    Returns a scalar loss.
    """
    observed = observed.to(dtype=logits.dtype)
    per_label = F.binary_cross_entropy_with_logits(logits, observed, reduction="none")
    weights = observed + zero_weight*(1 - observed)

    return (weights * per_label).sum() / weights.sum()


def nnpu_loss(pool_logits: Tensor, positive_logits: Tensor, class_priors: Tensor | list[float]) -> Tensor:
    """
    pool_logits:     (batch_size, n_labels), sampled from all training rows
    positive_logits: (n_positives, n_labels), column k contains scores for
                     molecules recorded positive for label k
    class_priors:    (n_labels,), estimated true prevalence for each label

    Returns a scalar loss.
    """
    priors = torch.as_tensor(class_priors, dtype=pool_logits.dtype, device=pool_logits.device)

    positive_risk = priors * F.softplus(-positive_logits).mean(dim=0)
    pool_as_negative = F.softplus(pool_logits).mean(dim=0)
    positive_as_negative = priors * F.softplus(positive_logits).mean(dim=0)

    negative_risk = (pool_as_negative - positive_as_negative).clamp_min(0)

    return (positive_risk + negative_risk).mean()


def ordinal_loss(logits: Tensor, ratings: Tensor) -> Tensor:
    """
    logits:  (batch_size, n_labels, 5), cumulative intensity logits
    ratings: (batch_size, n_labels), fractional panel ratings in [0, 5]

    Returns a scalar loss.
    """
    thresholds = torch.arange(5, dtype=logits.dtype, device=logits.device)
    targets = (ratings.to(logits).unsqueeze(-1) - thresholds).clamp(0, 1)
    return F.binary_cross_entropy_with_logits(logits, targets)
