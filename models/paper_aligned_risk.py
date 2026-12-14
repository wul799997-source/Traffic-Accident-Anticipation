"""Paper-aligned future-aware accident anticipation modules.

This file implements the trainable student-side modules described in
``bare_jrnl.pdf``:

* Base Accident Readout (time-risk initialization only)
* 3-s Future Risk Head
* Risk Evolution TCN with a reference-plus-temporal-increment structure
* Multi-Interval Risk Head for (0,1], (1,2], and (2,3] seconds
* Risk-enhanced state fusion
* Semantic Hard-Negative Predictor with a seven-step local causal field
* Accident Warning Head and Final 3-s Future Risk Head

The module consumes a sequence of shared accident states ``h`` with shape
``[batch, time, input_dim]``. Qwen3-VL is deliberately absent from the online
forward graph; its binary mask and teacher-derived difficulty weights are used
only by the training loss.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


@dataclass(frozen=True)
class PaperModelConfig:
    """Architecture configuration saved inside every paper-aligned checkpoint."""

    input_dim: int = 64
    future_dim: int = 64
    tcn_hidden_dim: int = 128
    tcn_feature_dim: int = 64
    tcn_layers: int = 3
    tcn_kernel_size: int = 3
    tcn_dropout: float = 0.1
    interval_hidden_dim: int = 64
    interval_dropout: float = 0.1
    shn_hidden_dim: int = 128
    shn_num_blocks: int = 3
    shn_kernel_size: int = 3
    shn_dropout: float = 0.2
    interval_count: int = 3
    alpha_init: float = 0.1

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class Chomp1d(nn.Module):
    """Remove right-side padding after a padded temporal convolution."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[..., :-self.chomp_size].contiguous()


class DilatedCausalResidualBlock(nn.Module):
    """Two-layer dilated causal residual block used by Risk Evolution TCN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (int(kernel_size) - 1) * int(dilation)
        self.conv1 = weight_norm(
            nn.Conv1d(
                int(in_channels),
                int(out_channels),
                kernel_size=int(kernel_size),
                dilation=int(dilation),
                padding=padding,
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.conv2 = weight_norm(
            nn.Conv1d(
                int(out_channels),
                int(out_channels),
                kernel_size=int(kernel_size),
                dilation=int(dilation),
                padding=padding,
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.dropout = nn.Dropout(float(dropout))
        self.residual = (
            nn.Identity()
            if int(in_channels) == int(out_channels)
            else nn.Conv1d(int(in_channels), int(out_channels), kernel_size=1)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.conv1.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.conv2.weight, mean=0.0, std=0.01)
        if isinstance(self.residual, nn.Conv1d):
            nn.init.normal_(self.residual.weight, mean=0.0, std=0.01)
            if self.residual.bias is not None:
                nn.init.zeros_(self.residual.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        y = self.dropout(F.relu(self.chomp1(self.conv1(x))))
        y = self.dropout(F.relu(self.chomp2(self.conv2(y))))
        return F.relu(y + residual)


class RiskEvolutionBackbone(nn.Module):
    """Stack of dilated causal blocks with dilations 1, 2, 4, ... ."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        blocks = []
        for index in range(int(layers)):
            blocks.append(
                DilatedCausalResidualBlock(
                    in_channels=int(input_dim) if index == 0 else int(hidden_dim),
                    out_channels=int(hidden_dim),
                    kernel_size=int(kernel_size),
                    dilation=2**index,
                    dropout=float(dropout),
                )
            )
        self.blocks = nn.Sequential(*blocks)
        self.layers = int(layers)
        self.kernel_size = int(kernel_size)

    @property
    def receptive_field(self) -> int:
        # Each residual block contains two convolutions.
        return 1 + 2 * (self.kernel_size - 1) * sum(2**i for i in range(self.layers))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.ndim != 3:
            raise ValueError(f"RiskEvolutionBackbone expects [B,T,D], got {tuple(h.shape)}")
        return self.blocks(h.transpose(1, 2)).transpose(1, 2)


class Future3RiskHead(nn.Module):
    """Short-term feature projection and auxiliary Future-3s readout."""

    def __init__(self, input_dim: int, feature_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(int(input_dim), int(feature_dim))
        self.readout = nn.Linear(int(feature_dim), 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature = F.relu(self.projection(h))
        logit = self.readout(feature).squeeze(-1)
        return feature, logit


class BaseAccidentReadout(nn.Module):
    """Initialization-only accident readout from the shared accident state.

    The paper defines ``z_base`` directly from the shared accident state and
    uses it only in the time-risk initialization objective ``L_base``.  A
    single linear readout is intentionally used here: the shared state encoder
    already carries the learned accident representation, and this head serves
    only to preserve basic accident discriminability while the temporal-risk
    branches are initialized.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.readout = nn.Linear(int(input_dim), 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.readout(h).squeeze(-1)


class RiskEvolutionTCN(nn.Module):
    """Reference mapping plus learnable temporal increment.

    During time-risk initialization the reference mapping may be trained.  In
    the final student stage call :meth:`freeze_reference_mapping` after loading
    the initialization checkpoint, matching the paper's Frozen Linear branch.
    The input is never detached, so gradients can still reach an upstream
    shared state encoder in a raw-video trainer.
    """

    def __init__(self, config: PaperModelConfig) -> None:
        super().__init__()
        self.backbone = RiskEvolutionBackbone(
            input_dim=config.input_dim,
            hidden_dim=config.tcn_hidden_dim,
            layers=config.tcn_layers,
            kernel_size=config.tcn_kernel_size,
            dropout=config.tcn_dropout,
        )
        self.reference_linear = nn.Linear(config.input_dim, config.tcn_feature_dim)
        self.delta_linear = nn.Linear(config.tcn_hidden_dim, config.tcn_feature_dim)
        self.alpha = nn.Parameter(torch.tensor(float(config.alpha_init), dtype=torch.float32))
        self.aux_readout = nn.Linear(config.tcn_feature_dim, 1)
        self._init_reference()

    def _init_reference(self) -> None:
        # Identity is a stable initialization when input and output dimensions
        # match. Otherwise Xavier initialization is used.
        with torch.no_grad():
            nn.init.zeros_(self.reference_linear.bias)
            if self.reference_linear.in_features == self.reference_linear.out_features:
                self.reference_linear.weight.copy_(
                    torch.eye(self.reference_linear.in_features, dtype=self.reference_linear.weight.dtype)
                )
            else:
                nn.init.xavier_uniform_(self.reference_linear.weight)

    @property
    def receptive_field(self) -> int:
        return self.backbone.receptive_field

    def freeze_reference_mapping(self) -> None:
        for parameter in self.reference_linear.parameters():
            parameter.requires_grad_(False)

    def unfreeze_reference_mapping(self) -> None:
        for parameter in self.reference_linear.parameters():
            parameter.requires_grad_(True)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temporal_hidden = self.backbone(h)
        reference = self.reference_linear(h)
        increment = self.delta_linear(temporal_hidden)
        feature = reference + self.alpha * increment
        logit = self.aux_readout(feature).squeeze(-1)
        return feature, logit, increment


class MultiIntervalRiskHead(nn.Module):
    """Conditional three-class interval distribution for the future 3 seconds.

    The three classes are mutually exclusive and correspond to
    ``(0,1]``, ``(1,2]`` and ``(2,3]`` seconds before the accident.

    ``pi_int`` is the conditional distribution

        P(interval=k | accident occurs within the next 3 seconds),

    therefore it is produced with Softmax and sums to one.  The scalar
    Future-3s probability is detached only when it is used as an auxiliary
    condition for predicting ``pi_int``.  The structured interval-risk vector
    is then formed as ``q_int = p_3s * pi_int``; this multiplication remains in
    the differentiable student path, matching the paper's risk-enhanced fusion.
    """

    def __init__(self, config: PaperModelConfig) -> None:
        super().__init__()
        self.future_projection = nn.Linear(config.future_dim, config.interval_hidden_dim)
        self.tcn_projection = nn.Linear(config.tcn_feature_dim, config.interval_hidden_dim)
        self.network = nn.Sequential(
            nn.Linear(config.interval_hidden_dim + 1, config.interval_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.interval_dropout),
            nn.Linear(config.interval_hidden_dim, config.interval_count),
        )

    def forward(
        self,
        future_feature: torch.Tensor,
        tcn_feature: torch.Tensor,
        future3_probability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Fuse the two temporal-risk feature streams.
        fused = self.future_projection(future_feature) + self.tcn_projection(tcn_feature)

        # p_3s is an auxiliary condition for the interval classifier.  Stop its
        # gradient on this conditioning branch only, as stated in the paper.
        clipped = future3_probability.detach().clamp(min=1e-6, max=1.0 - 1e-6)
        condition_logit = torch.logit(clipped).unsqueeze(-1)
        interval_logits = self.network(torch.cat([fused, condition_logit], dim=-1))

        # Mutually exclusive conditional interval distribution pi_int.
        interval_prob = torch.softmax(interval_logits, dim=-1)

        # Structured unconditional interval risk q_int = p_3s * pi_int.
        # Do NOT detach p_3s here: the downstream risk-enhanced fusion remains
        # differentiable with respect to the Future-3s branch.
        interval_risk = future3_probability.unsqueeze(-1) * interval_prob
        dominant_interval_risk = interval_risk.max(dim=-1).values
        return interval_logits, interval_prob, interval_risk, dominant_interval_risk


class RiskEnhancedStateFusion(nn.Module):
    """Residual projection of temporal-risk representations into ``h``."""

    def __init__(self, config: PaperModelConfig) -> None:
        super().__init__()
        in_dim = config.future_dim + config.tcn_feature_dim + config.interval_count
        self.projection = nn.Linear(in_dim, config.input_dim)
        self.norm = nn.LayerNorm(config.input_dim)

    def forward(
        self,
        h: torch.Tensor,
        future_feature: torch.Tensor,
        tcn_feature: torch.Tensor,
        interval_risk: torch.Tensor,
    ) -> torch.Tensor:
        # Fuse q_int rather than the conditional distribution pi_int.
        temporal = torch.cat([future_feature, tcn_feature, interval_risk], dim=-1)
        return self.norm(h + F.gelu(self.projection(temporal)))


class LocalCausalConvBlock(nn.Module):
    """One causal Conv1d layer with residual connection.

    Three blocks with kernel size 3 and dilation 1 produce a seven-step local
    receptive field. Seven is the recorded implementation of the paper's
    local ``R_final``; the manuscript does not uniquely specify this value.
    """

    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.left_padding = int(kernel_size) - 1
        self.conv = nn.Conv1d(int(channels), int(channels), kernel_size=int(kernel_size))
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = F.pad(x, (self.left_padding, 0))
        y = self.conv(y)
        y = self.dropout(F.gelu(y))
        return residual + y


class SemanticHardNegativePredictor(nn.Module):
    """Local causal task-decision refinement and the two final heads."""

    def __init__(self, config: PaperModelConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.input_dim)
        self.projection = nn.Linear(config.input_dim, config.shn_hidden_dim)
        self.dropout = nn.Dropout(config.shn_dropout)
        self.blocks = nn.ModuleList(
            [
                LocalCausalConvBlock(
                    channels=config.shn_hidden_dim,
                    kernel_size=config.shn_kernel_size,
                    dropout=config.shn_dropout,
                )
                for _ in range(config.shn_num_blocks)
            ]
        )
        self.warning_head = nn.Linear(config.shn_hidden_dim, 1)
        self.final_future3_head = nn.Linear(config.shn_hidden_dim, 1)
        self.kernel_size = int(config.shn_kernel_size)
        self.num_blocks = int(config.shn_num_blocks)

    @property
    def receptive_field(self) -> int:
        return 1 + self.num_blocks * (self.kernel_size - 1)

    def encode(self, h_enhanced: torch.Tensor) -> torch.Tensor:
        x = self.dropout(F.gelu(self.projection(self.norm(h_enhanced))))
        x = x.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return x.transpose(1, 2)

    def forward(self, h_enhanced: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature = self.encode(h_enhanced)
        warning_logit = self.warning_head(feature).squeeze(-1)
        future_logit = self.final_future3_head(feature).squeeze(-1)
        return feature, warning_logit, future_logit


class PaperAlignedAccidentModel(nn.Module):
    """Complete differentiable student-side risk reasoning chain."""

    def __init__(self, config: PaperModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or PaperModelConfig()
        self.base_accident = BaseAccidentReadout(self.config.input_dim)
        self.future3 = Future3RiskHead(self.config.input_dim, self.config.future_dim)
        self.risk_tcn = RiskEvolutionTCN(self.config)
        self.interval = MultiIntervalRiskHead(self.config)
        self.fusion = RiskEnhancedStateFusion(self.config)
        self.shn_predictor = SemanticHardNegativePredictor(self.config)

    def freeze_reference_mapping(self) -> None:
        self.risk_tcn.freeze_reference_mapping()

    def unfreeze_reference_mapping(self) -> None:
        self.risk_tcn.unfreeze_reference_mapping()

    def _validate_shared_states(self, shared_states: torch.Tensor) -> None:
        if shared_states.ndim != 3:
            raise ValueError(
                "PaperAlignedAccidentModel expects shared_states [B,T,D], "
                f"got {tuple(shared_states.shape)}"
            )
        if shared_states.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"Expected state dim {self.config.input_dim}, got {shared_states.shape[-1]}"
            )

    def forward_time_init(self, shared_states: torch.Tensor, *, include_base: bool = True) -> Dict[str, torch.Tensor]:
        """Forward graph used by Stage 1 time-risk initialization.

        Only the modules defined for ``Theta_temp`` are executed:

        * Base Accident Readout
        * 3-s Future Risk Head
        * Risk Evolution TCN
        * Multi-Interval Risk Head

        Risk-enhanced fusion and the final Warning / Final-3s heads are
        deliberately excluded from this graph.  This prevents Stage 1 from
        accidentally training the final student decision heads.
        """

        self._validate_shared_states(shared_states)

        base_accident_logit = self.base_accident(shared_states) if include_base else None
        future_feature, future3_logit = self.future3(shared_states)
        future3_prob = torch.sigmoid(future3_logit)
        tcn_feature, tcn_logit, temporal_increment = self.risk_tcn(shared_states)
        interval_logits, interval_prob, interval_risk, interval_max_risk = self.interval(
            future_feature,
            tcn_feature,
            future3_prob,
        )

        return {
            "shared_states": shared_states,
            "base_accident_logit": base_accident_logit,
            "base_accident_prob": torch.sigmoid(base_accident_logit) if include_base else None,
            "future3_feature": future_feature,
            "future3_logit": future3_logit,
            "future3_prob": future3_prob,
            "tcn_feature": tcn_feature,
            "tcn_logit": tcn_logit,
            "tcn_prob": torch.sigmoid(tcn_logit),
            "tcn_increment": temporal_increment,
            "interval_logits": interval_logits,
            "interval_prob": interval_prob,
            # Compatibility alias; semantics are pi_int.
            "interval_scores": interval_prob,
            "interval_risk": interval_risk,
            "interval_max_score": interval_max_risk,
        }

    def forward(self, shared_states: torch.Tensor, *, include_base: bool = True) -> Dict[str, torch.Tensor]:
        """Full student forward graph used by Stage 3 and online inference."""

        time_outputs = self.forward_time_init(shared_states, include_base=include_base)

        enhanced = self.fusion(
            shared_states,
            time_outputs["future3_feature"],
            time_outputs["tcn_feature"],
            time_outputs["interval_risk"],
        )
        shn_feature, warning_logit, final_future_logit = self.shn_predictor(enhanced)

        return {
            **time_outputs,
            "risk_enhanced_state": enhanced,
            "shn_feature": shn_feature,
            "warning_logit": warning_logit,
            "warning_prob": torch.sigmoid(warning_logit),
            "final_future3_logit": final_future_logit,
            "final_future3_prob": torch.sigmoid(final_future_logit),
        }



def load_paper_checkpoint(
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    *,
    strict: bool = True,
    freeze_reference: bool | None = None,
) -> tuple[PaperAlignedAccidentModel, dict]:
    """Load a checkpoint produced by the paper-aligned training scripts."""

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Invalid paper-aligned checkpoint: {checkpoint_path}")
    config_data = checkpoint.get("model_config", {})
    config = PaperModelConfig(**config_data)
    model = PaperAlignedAccidentModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    if freeze_reference is True:
        model.freeze_reference_mapping()
    elif freeze_reference is False:
        model.unfreeze_reference_mapping()
    return model, checkpoint


def trainable_parameter_names(module: nn.Module) -> Sequence[str]:
    return tuple(name for name, parameter in module.named_parameters() if parameter.requires_grad)


def set_requires_grad(module: nn.Module, enabled: bool, names: Iterable[str] | None = None) -> None:
    """Convenience helper used by staged training scripts."""

    selected = set(names) if names is not None else None
    for name, parameter in module.named_parameters():
        if selected is None or name in selected:
            parameter.requires_grad_(enabled)
