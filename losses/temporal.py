from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
from dataclasses import asdict,dataclass
from losses.objectives import masked_bce_with_logits,masked_multiclass_cross_entropy
TEMPORAL_SEMANTICS = 'paper_stage1_integer_frames_logical_den_v2'

def temporal_denominators(targets):
    return {'binary': float(targets['mask'].sum()),
            'interval': float(targets['interval_mask'].sum())}

@dataclass(frozen=True)
class Stage1LossConfig:
    """Weights for Equation (14).

    The manuscript lists lambda_3s=lambda_TCN=lambda_int=0.5 in Table I but
    does not separately report lambda_base^temp.  The default below uses 1.0
    for L_base and reuses the reported auxiliary weights for the three temporal
    terms.  All four values are exposed as CLI arguments and are stored in the
    checkpoint for reproducibility.
    """

    lambda_base: float = 1.0
    lambda_3s: float = 0.5
    lambda_tcn: float = 0.5
    lambda_int: float = 0.5

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def to_dict(self) -> Dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def compute_stage1_losses(
    outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    config: Stage1LossConfig,
    global_den=None,
) -> Dict[str, torch.Tensor]:
    """Equations (11)--(14), normalized over the whole logical update batch."""

    config.validate()
    mask = targets["mask"]
    future3 = targets["future3"]

    l_base = masked_bce_with_logits(
        outputs["base_accident_logit"],
        targets["warning"],
        mask,
        positive_weight=1.0,
    )
    l_3s = masked_bce_with_logits(
        outputs["future3_logit"],
        future3,
        mask,
        positive_weight=1.0,
    )
    l_tcn = masked_bce_with_logits(
        outputs["tcn_logit"],
        future3,
        mask,
        positive_weight=1.0,
    )
    l_int = masked_multiclass_cross_entropy(
        outputs["interval_logits"],
        targets["interval_class"],
        targets["interval_mask"],
        class_weight=None,
    )
    local = temporal_denominators(targets)
    den = local if global_den is None else global_den
    l_base = l_base * (local['binary'] + 1e-6) / (den['binary'] + 1e-6)
    l_3s = l_3s * (local['binary'] + 1e-6) / (den['binary'] + 1e-6)
    l_tcn = l_tcn * (local['binary'] + 1e-6) / (den['binary'] + 1e-6)
    l_int = l_int * local['interval'] / (den['interval'] + 1e-6)
    total = (
        float(config.lambda_base) * l_base
        + float(config.lambda_3s) * l_3s
        + float(config.lambda_tcn) * l_tcn
        + float(config.lambda_int) * l_int
    )
    return {
        "total": total,
        "base": l_base,
        "future3": l_3s,
        "tcn": l_tcn,
        "interval": l_int,
    }

