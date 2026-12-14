from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
from dataclasses import asdict,dataclass
import torch.nn.functional as F
@dataclass(frozen=True)
class LossConfig:
    """Loss coefficients and margins from the paper's main setting."""

    lambda_warn: float = 1.25
    lambda_fut: float = 1.0
    lambda_3s: float = 0.5
    lambda_tcn: float = 0.5
    lambda_int: float = 0.5
    beta_hn: float = 0.90
    beta_pm: float = 0.45
    gamma_hn: float = 0.28
    gamma_far: float = 0.42
    gamma_near: float = 0.60
    c_pm: float = 3.0

    def validate(self) -> None:
        if not (0.0 <= self.gamma_hn < self.gamma_far <= self.gamma_near <= 1.0):
            raise ValueError(
                "Margins must satisfy 0 <= gamma_hn < gamma_far <= gamma_near <= 1."
            )
        if self.c_pm <= 0:
            raise ValueError("c_pm must be positive.")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    positive_weight: float | Sequence[float] | torch.Tensor = 1.0,
) -> torch.Tensor:
    # A scalar is used for binary heads. A vector such as [w1, w2, w3]
    # broadcasts over the last dimension of the three interval logits.
    pos_weight = torch.as_tensor(
        positive_weight,
        device=logits.device,
        dtype=logits.dtype,
    )
    if torch.any(pos_weight <= 0):
        raise ValueError(f"positive_weight must be positive, got {positive_weight}")
    loss = F.binary_cross_entropy_with_logits(
        logits,
        target.to(logits.dtype),
        reduction="none",
        pos_weight=pos_weight,
    )
    mask = mask.to(logits.dtype)
    return (loss * mask).sum() / (mask.sum() + 1e-6)


def masked_multiclass_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    class_weight: Sequence[float] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy on valid Future-3s positions only.

    ``logits`` is ``[B,T,K]`` and ``target`` is the integer interval class
    ``[B,T]``.  Normal frames and accident frames farther than 3 seconds have
    no conditional interval category and are excluded by ``mask``.
    """

    if logits.ndim != 3:
        raise ValueError(f"interval logits must be [B,T,K], got {tuple(logits.shape)}")
    if target.shape != logits.shape[:-1] or mask.shape != target.shape:
        raise ValueError(
            "interval target/mask shape mismatch: "
            f"logits={tuple(logits.shape)}, target={tuple(target.shape)}, mask={tuple(mask.shape)}"
        )

    active = mask > 0
    if not torch.any(active):
        return logits.new_tensor(0.0)

    selected_target = target[active].long()
    if torch.any(selected_target < 0) or torch.any(selected_target >= logits.shape[-1]):
        raise ValueError(
            "Active interval targets must be valid class indices in [0,K). "
            f"Found range [{int(selected_target.min())}, {int(selected_target.max())}]"
        )

    weight = None
    if class_weight is not None:
        weight = torch.as_tensor(class_weight, device=logits.device, dtype=logits.dtype)
        if weight.numel() != logits.shape[-1]:
            raise ValueError(
                "interval class weight length must match K: "
                f"weights={tuple(weight.reshape(-1).tolist())}, K={logits.shape[-1]}"
            )
        if torch.any(weight <= 0):
            raise ValueError("interval class weights must be positive")

    return F.cross_entropy(logits[active], selected_target, weight=weight, reduction="mean")


def compute_paper_losses(
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    config: LossConfig,
    *,
    warning_positive_weight: float = 1.0,
    future_positive_weight: float = 1.0,
    interval_positive_weights: Sequence[float] = (1.0, 1.0, 1.0),
    enable_hard_negative: bool = True,
    enable_positive_margin: bool = True,
) -> Dict[str, torch.Tensor]:
    """Paper Equations (11)--(13), (15)--(20); HN/PM supervise Warning only."""

    config.validate()
    mask = targets["mask"]
    future3_target = targets["future3"]
    warning_target = targets["warning"]
    # L_int is a conditional three-class classification loss.  It is defined
    # only where y_3s=1, i.e. an accident will occur within the next 3 seconds.
    interval_mask = targets["interval_mask"] * mask

    l_3s = masked_bce_with_logits(
        outputs["future3_logit"],
        future3_target,
        mask,
        positive_weight=future_positive_weight,
    )
    l_tcn = masked_bce_with_logits(
        outputs["tcn_logit"],
        future3_target,
        mask,
        positive_weight=future_positive_weight,
    )
    # ``interval_positive_weights`` is kept in the function signature for
    # compatibility with older launch scripts.  Under the new mutually
    # exclusive formulation it is interpreted as ordinary CE class weights.
    # The paper-aligned default remains (1,1,1), i.e. unweighted CE.
    if len(tuple(interval_positive_weights)) != int(outputs["interval_logits"].shape[-1]):
        raise ValueError(
            "interval_positive_weights/class_weights length must match the "
            "interval-logit dimension: "
            f"weights={tuple(interval_positive_weights)}, "
            f"logits_shape={tuple(outputs['interval_logits'].shape)}"
        )
    l_int = masked_multiclass_cross_entropy(
        outputs["interval_logits"],
        targets["interval_class"],
        interval_mask,
        class_weight=interval_positive_weights,
    )
    l_warn = masked_bce_with_logits(
        outputs["warning_logit"],
        warning_target,
        mask,
        positive_weight=warning_positive_weight,
    )
    l_fut = masked_bce_with_logits(
        outputs["final_future3_logit"],
        future3_target,
        mask,
        positive_weight=future_positive_weight,
    )

    warning_probability = outputs["warning_prob"]
    hn_mask = batch["hard_negative_mask"].to(warning_probability.dtype) * mask
    hn_weight = batch["hard_negative_weight"].to(warning_probability.dtype) * hn_mask
    if enable_hard_negative and torch.any(hn_weight > 0):
        l_hn = (
            F.relu(warning_probability - float(config.gamma_hn)) * hn_weight
        ).sum() / (hn_weight.sum() + 1e-6)
    else:
        l_hn = warning_probability.new_tensor(0.0)

    pm_mask = (
        (targets["warning"] > 0.5)
        & (targets["delta"] > 0.0)
        & (targets["delta"] <= float(config.c_pm))
    ).to(mask.dtype) * mask
    if enable_positive_margin and torch.any(pm_mask > 0):
        delta = targets["delta"].clamp(min=0.0, max=float(config.c_pm))
        gamma_pos = float(config.gamma_far) + (
            float(config.gamma_near) - float(config.gamma_far)
        ) * (1.0 - delta / float(config.c_pm))
        l_pm = (
            F.relu(gamma_pos - warning_probability) * pm_mask
        ).sum() / (pm_mask.sum() + 1e-6)
    else:
        l_pm = warning_probability.new_tensor(0.0)

    l_sem_warn = l_warn + float(config.beta_hn) * l_hn + float(config.beta_pm) * l_pm
    total = (
        float(config.lambda_warn) * l_sem_warn
        + float(config.lambda_fut) * l_fut
        + float(config.lambda_3s) * l_3s
        + float(config.lambda_tcn) * l_tcn
        + float(config.lambda_int) * l_int
    )
    return {
        "total": total,
        "sem_warn": l_sem_warn,
        "warn": l_warn,
        "hard_negative": l_hn,
        "positive_margin": l_pm,
        "final_future3": l_fut,
        "future3_aux": l_3s,
        "tcn_aux": l_tcn,
        "interval": l_int,
    }

