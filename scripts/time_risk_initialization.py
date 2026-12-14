#!/usr/bin/env python3
"""Stage 1: raw-video time-risk initialization for the paper-aligned model.

This is the first formal entry script of the paper pipeline.  It reads the
DADA-2000 training/validation splits directly from video, unrolls the existing
DRIVE AccidentPolicy to obtain the shared accident state sequence h_1:T, and
optimizes only the modules that belong to Theta_temp:

    shared accident state encoder
    + Base Accident Readout
    + 3-s Future Risk Head
    + Risk Evolution TCN
    + Multi-Interval Risk Head

The Stage-1 objective is

    L_temp = lambda_base * L_base
           + lambda_3s   * L_3s
           + lambda_tcn  * L_TCN
           + lambda_int  * L_int

where L_int is a conditional 3-class cross-entropy evaluated only at positions
with y_3s = 1.  Final Warning / Final-3s heads, semantic hard negatives, Qwen,
and positive-margin constraints are deliberately absent from this stage.

The visual saliency extractor and fixation policy are frozen.  The shared
AccidentPolicy encoder (state_encoder, linear1, linear2, lstm_cell) is trainable,
so Stage 1 does NOT depend on exported NPZ features.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import torch
import yaml
from easydict import EasyDict
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.paper_aligned_risk import PaperAlignedAccidentModel, PaperModelConfig  # noqa: E402
from models.frontend.sac.sac import SAC
from datasets.dada2000 import PaperStage1DADA2KS
from datasets.transforms import ProcessFixations, ProcessImages
from models.frontend.environment import DashCamEnv
from datasets.targets import build_targets
from losses.objectives import masked_bce_with_logits, masked_multiclass_cross_entropy
from utils.io import set_seed, write_csv, write_json


from utils.runtime import _isolate_accident_state_encoder, _resolve_path, configure_stage1_drive_encoder, load_runtime_config, setup_raw_video_loaders, unroll_shared_states
from losses.temporal import Stage1LossConfig,compute_stage1_losses,temporal_denominators,TEMPORAL_SEMANTICS
from utils.checkpoints import sha256
from utils.provenance import source_snapshot

EXPECTED_STEPS = 30
EXPECTED_STATE_DIM = 64




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 raw-video time-risk initialization (paper aligned)."
    )
    parser.add_argument(
        "--config",
        default="configs/frontend.yml",
        help="Existing DRIVE SAC YAML used for the visual/RAE front end.",
    )
    parser.add_argument(
        "--dataset",
        default="data/DADA-2000",
        help="DADA-2000 root containing training/ and validation/.",
    )
    parser.add_argument(
        "--drive_checkpoint",
        required=True,
        help="Pretrained DRIVE/SAC checkpoint used to initialize the shared encoder.",
    )
    parser.add_argument(
        "--output_dir",
        default="output/paper_stage1_time_risk_init",
    )

    # Paper: AdamW, lr=1e-4, weight decay=1e-5, batch=32, epochs=50.
    # Raw video can be memory-heavy, so effective batch 32 is implemented as
    # micro_batch_size * grad_accum_steps by default.
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val_every", type=int, default=2, help="Validate epoch 1, every N epochs, and the final epoch; RNG consumption is preserved.")
    parser.add_argument("--visual_checkpoint", default="")
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--lambda_base", type=float, default=1.0)
    parser.add_argument("--lambda_3s", type=float, default=0.5)
    parser.add_argument("--lambda_tcn", type=float, default=0.5)
    parser.add_argument("--lambda_int", type=float, default=0.5)

    parser.add_argument(
        "--allow_nonpaper_sampling",
        action="store_true",
        help="Allow sampling/settings that do not yield 30 observation steps.",
    )
    parser.add_argument(
        "--skip_causal_check",
        action="store_true",
        help="Skip the Stage-1 causal-prefix invariance test.",
    )
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=0,
        help="0 = all batches; positive values are for smoke testing only.",
    )
    parser.add_argument(
        "--max_val_batches",
        type=int,
        default=0,
        help="0 = all batches; positive values are for smoke testing only.",
    )
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()












def configure_stage1_risk_model(model: PaperAlignedAccidentModel) -> list[torch.nn.Parameter]:
    # Freeze the entire full student first, then enable only Theta_temp modules.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.base_accident, model.future3, model.risk_tcn, model.interval):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    # In Stage 1 the reference mapping is trainable.  It is frozen only when
    # the Stage-3 student is initialized from Theta_temp.
    model.unfreeze_reference_mapping()

    selected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not selected:
        raise RuntimeError("No Stage-1 risk-model parameters are trainable.")
    return selected




def make_stage1_batch(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    toas: torch.Tensor,
    cur_times: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    return {
        "shared_states": hidden,
        "label": labels,
        "toa": toas,
        "cur_times": cur_times,
        "valid_mask": valid_mask,
    }




def _safe_auc(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target).reshape(-1)
    score = np.asarray(score).reshape(-1)
    finite = np.isfinite(target) & np.isfinite(score)
    target, score = target[finite], score[finite]
    if target.size == 0 or np.unique(target).size < 2:
        return float("nan")
    return float(roc_auc_score(target, score))


def _safe_ap(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target).reshape(-1)
    score = np.asarray(score).reshape(-1)
    finite = np.isfinite(target) & np.isfinite(score)
    target, score = target[finite], score[finite]
    if target.size == 0 or np.unique(target).size < 2:
        return float("nan")
    return float(average_precision_score(target, score))


def stage1_causal_check(
    model: PaperAlignedAccidentModel,
    *,
    input_dim: int,
    device: torch.device,
) -> None:
    """Verify that perturbing future h does not alter any Stage-1 past output."""

    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(2026)
    with torch.no_grad():
        x = torch.randn(2, 12, int(input_dim), generator=generator, device=device)
        baseline = model.forward_time_init(x)
        keys = ("base_accident_logit", "future3_logit", "tcn_logit", "interval_logits")
        for time_index in range(x.shape[1] - 1):
            altered = x.clone()
            altered[:, time_index + 1 :] = torch.randn(
                altered[:, time_index + 1 :].shape,
                generator=generator,
                device=device,
            )
            current = model.forward_time_init(altered)
            for key in keys:
                if not torch.allclose(
                    baseline[key][:, : time_index + 1],
                    current[key][:, : time_index + 1],
                    atol=1e-5,
                    rtol=1e-5,
                ):
                    error = float(
                        (
                            baseline[key][:, : time_index + 1]
                            - current[key][:, : time_index + 1]
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    raise RuntimeError(
                        f"Stage-1 causal check failed: key={key}, t={time_index}, max_error={error:.3e}"
                    )
    print("stage1_causal_check_pass=True")


def check_paper_alignment(
    cfg: EasyDict,
    agent: SAC,
    model: PaperAlignedAccidentModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
) -> None:
    problems = []
    if str(getattr(agent, "arch_type", "")).lower() != "rae":
        problems.append(f"DRIVE arch_type={getattr(agent, 'arch_type', None)}, expected rae")
    if int(agent.policy_accident.lstm_cell.hidden_size) != EXPECTED_STATE_DIM:
        problems.append(
            f"shared state dim={agent.policy_accident.lstm_cell.hidden_size}, expected {EXPECTED_STATE_DIM}"
        )
    if int(model.config.input_dim) != EXPECTED_STATE_DIM:
        problems.append(f"paper model input_dim={model.config.input_dim}, expected {EXPECTED_STATE_DIM}")
    if list(cfg.ENV.input_shape) != [480, 640]:
        problems.append(f"input_shape={cfg.ENV.input_shape}, expected [480, 640]")
    if int(model.config.tcn_layers) != 3:
        problems.append(f"TCN layers={model.config.tcn_layers}, expected 3")
    if int(model.config.tcn_kernel_size) != 3:
        problems.append(f"TCN kernel={model.config.tcn_kernel_size}, expected 3")
    if tuple(2**i for i in range(model.config.tcn_layers)) != (1, 2, 4):
        problems.append("TCN dilations are not {1,2,4}")
    if int(model.config.interval_count) != 3:
        problems.append(f"interval_count={model.config.interval_count}, expected 3")

    if problems:
        raise RuntimeError("Paper-alignment preflight failed:\n  - " + "\n  - ".join(problems))


def _limit_batches(loader: DataLoader, maximum: int) -> int:
    return len(loader) if int(maximum) <= 0 else min(len(loader), int(maximum))


def train_one_epoch(loader, env, agent, model, optimizer, loss_config, *, epoch,
                    grad_accum_steps, grad_clip, max_batches, expected_steps,
                    allow_nonpaper_sampling, no_progress):
    """One update per logical batch; each task uses its own global denominator."""
    model.train(); agent.policy_accident.train(); agent.policy_fixation.eval()
    agent.critic.eval(); agent.critic_target.eval()
    totals = {}; videos = 0; updates = 0; pending = []

    def update(group):
        nonlocal videos, updates
        den = {'binary': 0., 'interval': 0.}
        for video, _, _, info in group:
            steps = (video.shape[1] - env.len_clip + 1) // env.step_size
            time = (torch.arange(steps, dtype=torch.float64) * env.step_size / env.fps).expand(len(info), -1)
            t = build_targets(dict(label=info[:, 4], toa=info[:, 6], cur_times=time,
                                   valid_mask=torch.ones(len(info), steps)))
            for k, v in temporal_denominators(t).items(): den[k] += v
        optimizer.zero_grad(set_to_none=True)
        group_losses = {}
        for video, _, coords, info in group:
            hidden, labels, toa, time, valid = unroll_shared_states(env, agent, video, coords, info, require_grad=True)
            if not allow_nonpaper_sampling and hidden.shape[1] != expected_steps:
                raise RuntimeError('Unexpected temporal observation count')
            targets = build_targets(make_stage1_batch(hidden, labels, toa, time, valid))
            outputs = model.forward_time_init(hidden)
            losses = compute_stage1_losses(outputs, targets, loss_config, den)
            if not torch.isfinite(losses['total']): raise FloatingPointError('Stage1 loss is nonfinite')
            losses['total'].backward()
            for k, v in losses.items(): group_losses[k] = group_losses.get(k, 0.) + float(v.detach())
            videos += len(info)
        parameters = [p for g in optimizer.param_groups for p in g['params']]
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            raise FloatingPointError('Stage1 gradient is nonfinite')
        if grad_clip > 0: torch.nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
        optimizer.step(); updates += 1
        for k, v in group_losses.items(): totals[k] = totals.get(k, 0.) + v
        print(f'stage1 epoch={epoch} update={updates} videos={videos} loss={group_losses["total"]:.6f}', flush=True)

    iterator = loader if no_progress else tqdm(loader, total=_limit_batches(loader, max_batches), desc=f'stage1 {epoch}')
    for i, batch in enumerate(iterator):
        if max_batches and i >= max_batches: break
        pending.append(batch)
        if len(pending) == grad_accum_steps: update(pending); pending = []
    if pending: update(pending)
    if not updates: raise RuntimeError('Empty Stage1 training epoch')
    return {k: v / updates for k, v in totals.items()}


def evaluate_stage1(
    loader: DataLoader,
    env: DashCamEnv,
    agent: SAC,
    model: PaperAlignedAccidentModel,
    loss_config: Stage1LossConfig,
    *,
    max_batches: int,
    expected_steps: int,
    allow_nonpaper_sampling: bool,
    no_progress: bool,
) -> Dict[str, float]:
    model.eval()
    agent.policy_accident.eval()
    agent.policy_fixation.eval()

    loss_totals: Dict[str, float] = {}
    den_total = {"binary": 0., "interval": 0.}
    video_count = 0
    base_targets: list[np.ndarray] = []
    base_scores: list[np.ndarray] = []
    future_targets: list[np.ndarray] = []
    future_scores: list[np.ndarray] = []
    tcn_scores: list[np.ndarray] = []
    interval_targets: list[np.ndarray] = []
    interval_probs: list[np.ndarray] = []

    num_batches = _limit_batches(loader, max_batches)
    iterator = enumerate(loader)
    if not no_progress:
        iterator = tqdm(iterator, total=num_batches, desc="stage1 val")

    for batch_index, (video_data, _, coord_data, data_info) in iterator:
        if batch_index >= num_batches:
            break
        with torch.no_grad():
            hidden, labels, toas, cur_times, valid_mask = unroll_shared_states(
                env,
                agent,
                video_data,
                coord_data,
                data_info,
                require_grad=False,
            )
            if not allow_nonpaper_sampling and hidden.shape[1] != int(expected_steps):
                raise RuntimeError(
                    f"Validation sequence has {hidden.shape[1]} steps; expected {expected_steps}."
                )
            batch = make_stage1_batch(hidden, labels, toas, cur_times, valid_mask)
            targets = build_targets(batch)
            outputs = model.forward_time_init(hidden)
            losses = compute_stage1_losses(outputs, targets, loss_config)

        batch_size = int(hidden.shape[0])
        video_count += batch_size
        local_den = temporal_denominators(targets)
        for key in ['base', 'future3', 'tcn', 'interval']:
            name = 'interval' if key == 'interval' else 'binary'
            loss_totals[key] = loss_totals.get(key, 0.) + float(losses[key]) * (local_den[name] + 1e-6)
        for key, value in local_den.items(): den_total[key] += value

        valid = targets["mask"] > 0
        conditional = targets["interval_mask"] > 0
        base_targets.append(targets["warning"][valid].cpu().numpy())
        base_scores.append(outputs["base_accident_prob"][valid].cpu().numpy())
        future_targets.append(targets["future3"][valid].cpu().numpy())
        future_scores.append(outputs["future3_prob"][valid].cpu().numpy())
        tcn_scores.append(outputs["tcn_prob"][valid].cpu().numpy())
        if torch.any(conditional):
            interval_targets.append(targets["interval_class"][conditional].cpu().numpy())
            interval_probs.append(outputs["interval_prob"][conditional].cpu().numpy())

    metrics = {'loss_' + k: v / (den_total['interval' if k == 'interval' else 'binary'] + 1e-6)
               for k, v in loss_totals.items()}
    metrics['loss_total'] = (loss_config.lambda_base * metrics['loss_base'] +
                             loss_config.lambda_3s * metrics['loss_future3'] +
                             loss_config.lambda_tcn * metrics['loss_tcn'] +
                             loss_config.lambda_int * metrics['loss_interval'])

    base_y = np.concatenate(base_targets) if base_targets else np.empty(0, dtype=np.float32)
    base_p = np.concatenate(base_scores) if base_scores else np.empty(0, dtype=np.float32)
    future_y = np.concatenate(future_targets) if future_targets else np.empty(0, dtype=np.float32)
    future_p = np.concatenate(future_scores) if future_scores else np.empty(0, dtype=np.float32)
    tcn_p = np.concatenate(tcn_scores) if tcn_scores else np.empty(0, dtype=np.float32)

    metrics.update(
        {
            "Base AP": _safe_ap(base_y, base_p),
            "Base AUC": _safe_auc(base_y, base_p),
            "Future-3s AUC": _safe_auc(future_y, future_p),
            "TCN Future-3s AUC": _safe_auc(future_y, tcn_p),
        }
    )

    if interval_targets:
        cls = np.concatenate(interval_targets).astype(np.int64)
        prob = np.concatenate(interval_probs).astype(np.float64)
        predicted = np.argmax(prob, axis=1)
        selected = np.clip(prob[np.arange(cls.shape[0]), cls], 1e-12, 1.0)
        metrics["Interval Accuracy"] = float(np.mean(predicted == cls))
        metrics["Interval NLL"] = float(-np.log(selected).mean())
        aucs = []
        for k in range(prob.shape[1]):
            auc = _safe_auc((cls == k).astype(np.int64), prob[:, k])
            metrics[f"Interval-{k + 1} AUC"] = auc
            if math.isfinite(auc):
                aucs.append(auc)
        metrics["Interval macro AUC"] = float(np.mean(aucs)) if aucs else float("nan")
        metrics["Interval positions"] = float(cls.shape[0])
    else:
        metrics["Interval Accuracy"] = float("nan")
        metrics["Interval NLL"] = float("nan")
        metrics["Interval macro AUC"] = float("nan")
        metrics["Interval positions"] = 0.0

    return metrics


def _stage1_state_dict(model: PaperAlignedAccidentModel) -> Dict[str, torch.Tensor]:
    prefixes = ("base_accident.", "future3.", "risk_tcn.", "interval.")
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key.startswith(prefixes)
    }


def save_stage1_checkpoint(
    path: str,
    *,
    model: PaperAlignedAccidentModel,
    agent: SAC,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_losses: Mapping[str, float],
    val_metrics: Mapping[str, float],
    args: argparse.Namespace,
    cfg: EasyDict,
    loss_config: Stage1LossConfig,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    checkpoint = {
        # Full model state is retained for compatibility.  Fusion/final heads
        # are untrained in Stage 1; use time_risk_state_dict for selective Stage
        # 2/3 loading.
        "model_state_dict": model.state_dict(),
        "time_risk_state_dict": _stage1_state_dict(model),
        "policy_accident_state_dict": agent.policy_accident.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "training_semantics": TEMPORAL_SEMANTICS,
        "debug_run": bool(args.max_train_batches or args.max_val_batches or args.allow_nonpaper_sampling),
        "source_snapshot": source_snapshot(),
        "validation_every_epochs": int(args.val_every),
        "validation_performed_this_epoch": bool(args._validation_performed),
        "last_validation_epoch": int(args._last_validation_epoch),
        "provenance": {"drive_checkpoint": sha256(args.drive_checkpoint),
                       "config": sha256(cfg._config_path),
                       "training": sha256(os.path.join(cfg.ENV.data_path,'training/training.txt')),
                       "validation": sha256(os.path.join(cfg.ENV.data_path,'validation/validation.txt'))},
        "model_config": model.config.to_dict(),
        "stage1_loss_config": loss_config.to_dict(),
        "train_losses": dict(train_losses),
        "metrics": dict(val_metrics),
        "stage": "paper_stage1_time_risk_initialization_raw_video",
        "trained_paper_modules": [
            "base_accident",
            "future3",
            "risk_tcn",
            "interval",
        ],
        "untrained_paper_modules": ["fusion", "shn_predictor"],
        "trainable_shared_accident_encoder": True,
        "frozen_visual_saliency_extractor": True,
        "frozen_fixation_policy": True,
        "accident_state_encoder_isolated_from_fixation_shared_weights": True,
        "drive_checkpoint": os.path.abspath(args.drive_checkpoint),
        "config_path": os.path.abspath(cfg._config_path),
        "dataset": os.path.abspath(cfg.ENV.data_path),
        "split_definition": "retain every explicit train/validation clip row from list files",
        "toa_definition": "(original_toa_frame - clip_start_frame) / 30.0 seconds",
        "current_time_definition": "t_j = j * env.step_size / env.fps",
        "micro_batch_size": int(args.micro_batch_size),
        "grad_accum_steps": int(args.grad_accum_steps),
        "effective_batch_size": int(args.micro_batch_size) * int(args.grad_accum_steps),
        "paper_target_batch_size": 32,
        "optimizer": "AdamW",
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
    }
    torch.save(checkpoint, path)


def main() -> None:
    args = parse_args()
    if args.micro_batch_size <= 0 or args.grad_accum_steps <= 0:
        raise ValueError("micro_batch_size and grad_accum_steps must be positive.")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive.")

    if args.val_every <= 0: raise ValueError('val_every must be positive')
    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        raise FileExistsError('Use a new Stage1 output directory')
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    cfg = load_runtime_config(args, device)

    if not os.path.isdir(cfg.ENV.data_path):
        raise FileNotFoundError(cfg.ENV.data_path)
    drive_checkpoint = _resolve_path(args.drive_checkpoint)
    if not os.path.isfile(drive_checkpoint):
        raise FileNotFoundError(drive_checkpoint)
    args.drive_checkpoint = drive_checkpoint

    # Frozen visual feature extractor/environment.
    env = DashCamEnv(cfg.ENV, device=device)
    env.set_model(pretrained=True, weight_file=cfg.ENV.env_model)
    env.observe_model.requires_grad_(False); env.observe_model.eval()
    cfg.ENV.output_shape = env.output_shape

    train_loader, val_loader = setup_raw_video_loaders(
        cfg,
        batch_size=args.micro_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"train_videos={len(train_loader.dataset)} val_videos={len(val_loader.dataset)}")

    # DRIVE initializes the shared state encoder and the frozen fixation policy.
    agent = SAC(cfg.SAC, device=device)
    agent.load_models_from_file(drive_checkpoint)
    encoder_parameters = configure_stage1_drive_encoder(agent)

    shared_dim = int(agent.policy_accident.lstm_cell.hidden_size)
    model_config = PaperModelConfig(input_dim=shared_dim)
    model = PaperAlignedAccidentModel(model_config).to(device)
    risk_parameters = configure_stage1_risk_model(model)

    check_paper_alignment(cfg, agent, model, train_loader, val_loader, args)
    if not args.skip_causal_check:
        stage1_causal_check(model, input_dim=shared_dim, device=device)

    loss_config = Stage1LossConfig(
        lambda_base=args.lambda_base,
        lambda_3s=args.lambda_3s,
        lambda_tcn=args.lambda_tcn,
        lambda_int=args.lambda_int,
    )
    loss_config.validate()

    # Same learning rate for the Stage-1 paper modules and the shared state
    # encoder: the manuscript reports a single initial LR of 1e-4.
    optimizer = torch.optim.AdamW(
        [
            {"params": risk_parameters, "lr": float(args.lr)},
            {"params": encoder_parameters, "lr": float(args.lr)},
        ],
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    effective_batch = int(args.micro_batch_size) * int(args.grad_accum_steps)
    print(
        f"optimizer=AdamW lr={args.lr:g} weight_decay={args.weight_decay:g} "
        f"micro_batch={args.micro_batch_size} grad_accum={args.grad_accum_steps} "
        f"effective_batch={effective_batch} epochs={args.epochs}"
    )
    if effective_batch != 32:
        print(
            "WARNING: effective batch size differs from the paper value 32. "
            "For strict alignment use micro_batch_size * grad_accum_steps = 32."
        )

    write_json(
        os.path.join(args.output_dir, "stage1_config.json"),
        {
            "args": vars(args),
            "training_semantics": TEMPORAL_SEMANTICS,
            "source_snapshot": source_snapshot(),
            "model_config": model.config.to_dict(),
            "stage1_loss_config": loss_config.to_dict(),
            "train_videos": len(train_loader.dataset),
            "val_videos": len(val_loader.dataset),
            "split_definition": "retain every explicit train/validation clip row from list files",
            "toa_definition": "(original_toa_frame - clip_start_frame) / 30.0 seconds",
            "current_time_definition": "t_j = j * env.step_size / env.fps",
            "effective_batch_size": effective_batch,
            "trainable_policy_accident_parameters": [
                name
                for name, parameter in agent.policy_accident.named_parameters()
                if parameter.requires_grad
            ],
            "trainable_paper_parameters": [
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            ],
        },
    )

    best_val_loss = float("inf")
    best_epoch = -1
    rows = []
    best_path = os.path.join(args.output_dir, "best_time_risk_init.pt")
    last_path = os.path.join(args.output_dir, "last_time_risk_init.pt")

    latest_val_metrics = {}
    args._last_validation_epoch = -1
    for epoch in range(1, int(args.epochs) + 1):
        train_losses = train_one_epoch(
            train_loader,
            env,
            agent,
            model,
            optimizer,
            loss_config,
            epoch=epoch,
            grad_accum_steps=args.grad_accum_steps,
            grad_clip=args.grad_clip,
            max_batches=args.max_train_batches,
            expected_steps=EXPECTED_STEPS,
            allow_nonpaper_sampling=args.allow_nonpaper_sampling,
            no_progress=args.no_progress,
        )
        do_validation = epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs
        args._validation_performed = do_validation
        if do_validation:
            val_metrics = evaluate_stage1(
                val_loader,
                env,
                agent,
                model,
                loss_config,
                max_batches=args.max_val_batches,
                expected_steps=EXPECTED_STEPS,
                allow_nonpaper_sampling=args.allow_nonpaper_sampling,
                no_progress=args.no_progress,
            )
            latest_val_metrics = val_metrics
            args._last_validation_epoch = epoch
        else:
            val_metrics = latest_val_metrics

        val_total = float(val_metrics.get("loss_total", float("nan"))) if do_validation else float("nan")
        row: Dict[str, float | int] = {"epoch": epoch, "validation_performed": int(do_validation)}
        row.update({f"train_{key}": float(value) for key, value in train_losses.items()})
        if do_validation: row.update({f"val_{key}": float(value) for key, value in val_metrics.items()})
        rows.append(row)
        write_csv(os.path.join(args.output_dir, "train_log.csv"), rows)

        save_stage1_checkpoint(
            last_path,
            model=model,
            agent=agent,
            optimizer=optimizer,
            epoch=epoch,
            train_losses=train_losses,
            val_metrics=val_metrics,
            args=args,
            cfg=cfg,
            loss_config=loss_config,
        )
        if do_validation and math.isfinite(val_total) and val_total < best_val_loss:
            best_val_loss = val_total
            best_epoch = epoch
            save_stage1_checkpoint(
                best_path,
                model=model,
                agent=agent,
                optimizer=optimizer,
                epoch=epoch,
                train_losses=train_losses,
                val_metrics=val_metrics,
                args=args,
                cfg=cfg,
                loss_config=loss_config,
            )

        print(
            f"epoch={epoch:02d} "
            f"train_total={train_losses.get('total', float('nan')):.6f} "
            f"Lbase={train_losses.get('base', float('nan')):.6f} "
            f"L3s={train_losses.get('future3', float('nan')):.6f} "
            f"LTCN={train_losses.get('tcn', float('nan')):.6f} "
            f"Lint={train_losses.get('interval', float('nan')):.6f} "
            f"val_total={val_total:.6f} "
            f"BaseAP={val_metrics.get('Base AP', float('nan')):.5f} "
            f"Future3AUC={val_metrics.get('Future-3s AUC', float('nan')):.5f} "
            f"TCNAUC={val_metrics.get('TCN Future-3s AUC', float('nan')):.5f} "
            f"IntervalAcc={val_metrics.get('Interval Accuracy', float('nan')):.5f} "
            f"IntervalMacroAUC={val_metrics.get('Interval macro AUC', float('nan')):.5f}"
        )

    if best_epoch < 0:
        # This normally occurs only in a tiny smoke test where validation has no
        # valid samples.  Keep a usable checkpoint rather than failing silently.
        save_stage1_checkpoint(
            best_path,
            model=model,
            agent=agent,
            optimizer=optimizer,
            epoch=int(args.epochs),
            train_losses=train_losses,
            val_metrics=val_metrics,
            args=args,
            cfg=cfg,
            loss_config=loss_config,
        )
        best_epoch = int(args.epochs)

    print(f"best_epoch={best_epoch}")
    print(f"best_checkpoint={best_path}")
    print(f"last_checkpoint={last_path}")
    env.close()


if __name__ == "__main__":
    main()
