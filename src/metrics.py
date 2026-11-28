from __future__ import annotations

import torch


def mean_feature_distance(real: torch.Tensor, fake: torch.Tensor) -> float:
    """Deterministic lightweight proxy for early smoke tests.

    Final runs should use a documented FID/KID implementation when feasible.
    """
    return float((real.mean(0) - fake.mean(0)).pow(2).mean().sqrt().item())
