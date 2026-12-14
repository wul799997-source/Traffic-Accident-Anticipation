#!/usr/bin/env python3
"""Stage 2: build offline semantic hard-negative supervision from raw video.

Formal paper path
-----------------
1. Restore the Stage-1 *shared AccidentPolicy encoder* and the three temporal
   risk modules (Future-3s, Risk Evolution TCN, Multi-Interval) from
   ``best_time_risk_init.pt``.
2. Freeze the teacher completely and score only video-level negative training
   clips.  The candidate score is **exactly the frozen Future-3s probability**
   ``p_3s^tea``; interval maxima are never used for candidate selection.
3. Keep every valid negative position with ``teacher_score >= delta_HN``.
4. Map each sampled candidate to its exact current raw-video frame.  Qwen3-VL
   receives only that image plus a fixed semantic prompt; it never receives the
   dataset label, teacher score, TOA, history, or future frames.
5. Save the fixed binary semantic mask and continuous hard-negative weight

       w_HN = I[candidate] * m_HN
              * clip((score-delta_HN)/(1-delta_HN+eps), 0, 1)

   for Stage-3 student training.

To reduce Qwen cost without changing training supervision, repeated candidate
occurrences that map to the same raw frame are semantically evaluated once and
broadcast back to every occurrence.  No top-k/per-video/frame-gap filtering is
applied in a formal run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.paper_aligned_risk import PaperAlignedAccidentModel, PaperModelConfig  # noqa: E402
from models.frontend.sac.sac import SAC
from datasets.transforms import ProcessFixations, ProcessImages
from models.frontend.environment import DashCamEnv
from datasets.dada2000 import PaperStage1DADA2KS
from datasets.semantic_protocol import build_candidate_mask, build_hard_negative_weight, candidate_occurrences, compute_teacher_difficulty, raw_frame_index, unique_frame_keys

from datasets.semantic_cache import semantic_provenance
from utils.checkpoints import sha256
from utils.provenance import source_snapshot

EXPECTED_STEPS = 30
EXPECTED_STATE_DIM = 64
DEFAULT_DELTA_HN = 0.4

BINARY_PROMPT = """Inspect only this single current dashcam frame.
Do not infer or use a dataset label, model score, accident time, past motion, future trajectory, or accident outcome.
Return true only when the visible frame is a safe but visually confusing traffic scene that is useful for false-alarm suppression. Examples include normal close following without an immediate visible collision path; an intersection with traffic participants but no immediate visible path conflict; a pedestrian or cyclist near the road but outside the ego vehicle's visible travel path; a salient parked or stationary vehicle without an immediate conflict; or partial occlusion that looks risky while the current frame contains no clear immediate-danger evidence.
Return false for an obvious immediate conflict, a road user visibly entering the ego path, severe blur/uncertainty, or an ordinary clear safe road without a concrete confusing factor.
Output strict JSON with exactly one key and no other text:
{\"usable\": true}
or
{\"usable\": false}
"""


class IndexedSubset(Dataset):
    """Subset that also returns the original Stage-1 row index."""

    def __init__(self, dataset: Dataset, indices: Iterable[int]) -> None:
        self.dataset = dataset
        self.indices = [int(index) for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        original_index = self.indices[int(index)]
        video_data, salmap_data, coord_data, data_info = self.dataset[original_index]
        return video_data, salmap_data, coord_data, data_info, original_index


@dataclass
class TeacherArtifacts:
    labels: np.ndarray
    vids: np.ndarray
    clip_start_frames: np.ndarray
    clip_end_frames: np.ndarray
    original_toa_frames: np.ndarray
    cur_times: np.ndarray
    valid_mask: np.ndarray
    raw_frame_indices: np.ndarray
    teacher_score: np.ndarray
    candidate_mask: np.ndarray
    difficulty: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 frozen-teacher + Qwen3-VL semantic hard-negative construction."
    )
    parser.add_argument("--stage1_checkpoint", required=True)
    parser.add_argument("--visual_checkpoint", default="")
    parser.add_argument("--config", default="", help="Override Stage-1 config path.")
    parser.add_argument("--dataset", default="", help="Override Stage-1 dataset root.")
    parser.add_argument("--drive_checkpoint", default="", help="Override original DRIVE checkpoint path.")
    parser.add_argument("--output_dir", default="output/paper_stage2_semantic_hn")
    parser.add_argument(
        "--reuse_teacher_cache",
        default="",
        help="Reuse a previously generated frozen_teacher_train.npz and skip raw-video Teacher scoring.",
    )
    parser.add_argument("--candidate_threshold", type=float, default=DEFAULT_DELTA_HN)
    parser.add_argument("--batch_size", type=int, default=4, help="Raw-video teacher inference batch size.")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--teacher_only", action="store_true", help="Stop after frozen-teacher cache generation.")
    parser.add_argument(
        "--max_teacher_batches",
        type=int,
        default=0,
        help="Smoke only. 0 scores every negative training clip.",
    )
    parser.add_argument(
        "--allow_incomplete_teacher_cache",
        action="store_true",
        help="Required when max_teacher_batches > 0.",
    )

    parser.add_argument("--qwen_model_path", default="Qwen3-VL-2B-Instruct")
    parser.add_argument("--qwen_max_new_tokens", type=int, default=32)
    parser.add_argument(
        "--reuse_qwen_jsonl",
        default="",
        help="Reuse prior per-raw-frame Qwen annotations (same prompt/model expected).",
    )
    parser.add_argument(
        "--keep_extracted_frames",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--dry_run_keep_all",
        action="store_true",
        help="Smoke only: treat processed candidate frames as semantic usable without loading Qwen.",
    )
    parser.add_argument(
        "--max_qwen_frames",
        type=int,
        default=0,
        help="Smoke only: semantic-process at most this many unique raw frames. 0 = every candidate frame.",
    )
    parser.add_argument(
        "--allow_incomplete_semantic_cache",
        action="store_true",
        help="Required when max_qwen_frames > 0; incomplete cache must never be used for formal Stage 3.",
    )
    parser.add_argument(
        "--allow_nonstandard_protocol",
        action="store_true",
        help="Allow debug initialization/nonstandard sampling; split size is user-defined.",
    )
    return parser.parse_args()


def _resolve_path(path: str, *, base_dir: str | None = None) -> str:
    if not path:
        return ""
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return os.path.abspath(path)
    candidates = []
    if base_dir:
        candidates.append(os.path.join(base_dir, path))
    candidates.append(os.path.join(PROJECT_ROOT, path))
    candidates.append(os.path.abspath(path))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(candidates[0])


def _load_torch_checkpoint(path: str, device: torch.device | str = "cpu") -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _stage1_value(args_value: str, checkpoint: Mapping[str, object], key: str) -> str:
    value = str(args_value or checkpoint.get(key, "") or "")
    return value


def load_runtime_config(
    args: argparse.Namespace,
    stage1_checkpoint: Mapping[str, object],
    device: torch.device,
) -> EasyDict:
    config_path = _resolve_path(_stage1_value(args.config, stage1_checkpoint, "config_path"))
    if not config_path or not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"Stage-2 config not found: {config_path!r}. Pass --config explicitly if the Stage-1 path moved."
        )
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = EasyDict(yaml.safe_load(handle))

    dataset = _stage1_value(args.dataset, stage1_checkpoint, "dataset")
    dataset = _resolve_path(dataset)
    if not os.path.isdir(dataset):
        raise FileNotFoundError(
            f"Stage-2 dataset not found: {dataset!r}. Pass --dataset explicitly if it moved."
        )
    cfg.ENV.data_path = dataset
    cfg.ENV.batch_size = int(args.batch_size)
    cfg.ENV.data_aug = False  # PaperStage1DADA2KS controls row preservation itself.
    cfg.SAC.image_shape = cfg.ENV.image_shape
    cfg.SAC.input_shape = cfg.ENV.input_shape
    cfg.SAC.batch_size = int(args.batch_size)


    config_dir = os.path.dirname(config_path)
    cfg.ENV.env_model = (_resolve_path(args.visual_checkpoint) if args.visual_checkpoint else _resolve_path(str(cfg.ENV.env_model), base_dir=config_dir))
    cfg.device = device
    cfg._config_path = config_path
    return cfg


def build_training_dataset(cfg: EasyDict) -> PaperStage1DADA2KS:
    transform_dict = {
        "image": transforms.Compose(
            [
                ProcessImages(
                    cfg.ENV.input_shape,
                    mean=[0.218, 0.220, 0.209],
                    std=[0.277, 0.280, 0.277],
                )
            ]
        ),
        "salmap": transforms.Compose([ProcessImages(cfg.ENV.output_shape)]),
        "fixpt": transforms.Compose(
            [ProcessFixations(cfg.ENV.input_shape, cfg.ENV.image_shape)]
        ),
    }
    return PaperStage1DADA2KS(
        cfg.ENV.data_path,
        "training",
        interval=cfg.ENV.frame_interval,
        transforms=transform_dict,
        use_salmap=cfg.ENV.use_salmap,
    )


def isolate_accident_state_encoder(agent: SAC) -> None:
    """Keep the Stage-1 trained accident encoder independent of fixation weights."""
    if getattr(agent, "arch_type", "") != "rae":
        return
    for layer in agent.policy_accident.state_encoder.encoder:
        if isinstance(layer, torch.nn.Linear):
            layer.weight = torch.nn.Parameter(layer.weight.detach().clone())
            if layer.bias is not None:
                layer.bias = torch.nn.Parameter(layer.bias.detach().clone())


def restore_frozen_teacher(
    cfg: EasyDict,
    stage1_checkpoint: Mapping[str, object],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[SAC, PaperAlignedAccidentModel, str]:
    drive_path = _resolve_path(
        _stage1_value(args.drive_checkpoint, stage1_checkpoint, "drive_checkpoint")
    )
    if not drive_path or not os.path.isfile(drive_path):
        raise FileNotFoundError(
            f"Original DRIVE checkpoint not found: {drive_path!r}. Pass --drive_checkpoint explicitly."
        )

    # Original DRIVE supplies the frozen fixation path.  Isolate accident weights
    # before loading the Stage-1-trained AccidentPolicy so fixation remains at the
    # original DRIVE checkpoint values.
    agent = SAC(cfg.SAC, device=device)
    agent.load_models_from_file(drive_path)
    isolate_accident_state_encoder(agent)
    if "policy_accident_state_dict" not in stage1_checkpoint:
        raise RuntimeError("Stage-1 checkpoint lacks policy_accident_state_dict")
    agent.policy_accident.load_state_dict(stage1_checkpoint["policy_accident_state_dict"], strict=True)
    for module in [agent.policy_accident, agent.policy_fixation, agent.critic, agent.critic_target]:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if getattr(agent, "decoder", None) is not None:
        agent.decoder.eval()
        for parameter in agent.decoder.parameters():
            parameter.requires_grad_(False)

    model_config_dict = dict(stage1_checkpoint.get("model_config", {}))
    if not model_config_dict:
        model_config_dict = {"input_dim": int(agent.policy_accident.lstm_cell.hidden_size)}
    model = PaperAlignedAccidentModel(PaperModelConfig(**model_config_dict)).to(device)
    if "time_risk_state_dict" not in stage1_checkpoint:
        raise RuntimeError("Stage-1 checkpoint lacks time_risk_state_dict")
    incompatible = model.load_state_dict(stage1_checkpoint["time_risk_state_dict"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    allowed_missing_prefixes = ("fusion.", "shn_predictor.")
    bad_missing = [
        key for key in incompatible.missing_keys if not key.startswith(allowed_missing_prefixes)
    ]
    if unexpected or bad_missing:
        raise RuntimeError(
            f"Stage-1 time-risk checkpoint mismatch: unexpected={unexpected}, bad_missing={bad_missing}"
        )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Stage-2 Teacher definition excludes BaseAccidentReadout and the untrained
    # final heads.  They may exist in the container model but are never called.
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Frozen Teacher contains trainable risk-model parameters")
    if any(parameter.requires_grad for parameter in agent.policy_accident.parameters()):
        raise RuntimeError("Frozen Teacher contains trainable shared-encoder parameters")
    return agent, model, drive_path


def unroll_teacher_batch(
    env: DashCamEnv,
    agent: SAC,
    video_data: torch.Tensor,
    coord_data: torch.Tensor,
    data_info: torch.Tensor,
) -> torch.Tensor:
    state = env.set_data(video_data, coord_data, data_info)
    batch_size = int(video_data.shape[0])
    hidden_size = int(agent.policy_accident.lstm_cell.hidden_size)
    rnn_state = (
        torch.zeros(batch_size, hidden_size, device=env.device),
        torch.zeros(batch_size, hidden_size, device=env.device),
    )
    hidden_steps = []
    with torch.no_grad():
        for _ in range(int(env.max_steps)):
            state_max = state[:, : agent.dim_state_acc]
            state_avg = state[:, agent.dim_state_acc :]
            acc_state = state if agent.arch_type == "rae" else state_max
            fix_state = state if agent.arch_type == "rae" else state_avg
            mean_acc, _, rnn_state, _, aux = agent.policy_accident(
                acc_state,
                rnn_state,
                detach=False,
                return_feature=True,
            )
            hidden_steps.append(aux["acc_hidden"])
            _, _, fixation_mean = agent.policy_fixation.sample(fix_state)
            if agent.policy_accident.policy_type == "Gaussian":
                accident_action = (
                    torch.tanh(mean_acc) * agent.policy_accident.action_scale
                    + agent.policy_accident.action_bias
                )
            else:
                accident_action = mean_acc
            actions = torch.cat([accident_action, fixation_mean], dim=1)
            state, _, _ = env.step(actions, isTraining=False)
    return torch.stack(hidden_steps, dim=1)


def teacher_future3_forward(
    model: PaperAlignedAccidentModel,
    shared_states: torch.Tensor,
) -> torch.Tensor:
    """Stage-2 candidate score: frozen 3-s Future Risk Head probability only.

    The TCN and Multi-Interval modules are restored and frozen as part of the
    Teacher checkpoint, but they are not executed for every negative position
    because Equation (5) uses only ``p_3s^tea``.  Skipping computations that
    cannot change candidate selection reduces Stage-2 runtime without changing
    the resulting supervision.
    """
    with torch.no_grad():
        _, future3_logit = model.future3(shared_states)
        return torch.sigmoid(future3_logit)


def _limit_batches(total: int, maximum: int) -> int:
    return min(total, int(maximum)) if int(maximum) > 0 else total


def score_frozen_teacher(
    cfg: EasyDict,
    dataset: PaperStage1DADA2KS,
    agent: SAC,
    model: PaperAlignedAccidentModel,
    env: DashCamEnv,
    args: argparse.Namespace,
) -> TeacherArtifacts:
    labels = np.asarray(dataset.labels, dtype=np.int64)
    negative_indices = np.flatnonzero(labels == 0).astype(np.int64)
    indexed = IndexedSubset(dataset, negative_indices.tolist())
    loader = DataLoader(
        indexed,
        batch_size=int(args.batch_size),
        shuffle=False,
        drop_last=False,
        num_workers=int(args.num_workers),
        pin_memory=False,
    )

    steps = int((len(range(dataset.clips[0][0], dataset.clips[0][1] + 1, dataset.interval)) - int(env.len_clip) + 1) // int(env.step_size))
    if steps <= 0:
        raise RuntimeError("Invalid Stage-2 observation step count")
    n = len(dataset)
    teacher_score = np.full((n, steps), np.nan, dtype=np.float32)
    valid_mask = np.ones((n, steps), dtype=np.float32)
    cur_time_1d = (
        np.arange(steps, dtype=np.float32)
        * float(env.step_size)
        / float(env.fps)
    )
    cur_times = np.repeat(cur_time_1d[None, :], n, axis=0)

    max_batches = _limit_batches(len(loader), int(args.max_teacher_batches))
    iterator = enumerate(loader)
    if not args.no_progress:
        iterator = tqdm(iterator, total=max_batches, desc="stage2 frozen teacher")

    scored_rows = 0
    for batch_index, (video_data, _, coord_data, data_info, original_indices) in iterator:
        if batch_index >= max_batches:
            break
        hidden = unroll_teacher_batch(env, agent, video_data, coord_data, data_info)
        if hidden.shape[1] != steps:
            raise RuntimeError(f"Teacher unroll produced {hidden.shape[1]} steps; expected {steps}")
        score = teacher_future3_forward(model, hidden).detach().cpu().numpy().astype(np.float32)
        indices = np.asarray(original_indices, dtype=np.int64).reshape(-1)
        teacher_score[indices] = score
        scored_rows += len(indices)

    if int(args.max_teacher_batches) == 0 and scored_rows != len(negative_indices):
        raise RuntimeError(
            f"Formal Teacher scoring incomplete: scored {scored_rows}/{len(negative_indices)} negative rows"
        )

    clip_start = np.asarray([clip[0] for clip in dataset.clips], dtype=np.int32)
    clip_end = np.asarray([clip[1] for clip in dataset.clips], dtype=np.int32)
    raw_frames = np.empty((n, steps), dtype=np.int32)
    for i in range(n):
        for t in range(steps):
            raw_frames[i, t] = raw_frame_index(
                int(clip_start[i]), t, int(cfg.ENV.frame_interval), int(cfg.ENV.step_size)
            )

    candidate = build_candidate_mask(labels, valid_mask, teacher_score, args.candidate_threshold)
    difficulty = compute_teacher_difficulty(teacher_score, candidate, args.candidate_threshold)

    if np.any(candidate[labels == 1]):
        raise RuntimeError("Stage-2 candidate mask contains accident-video positions")
    if not np.all(np.isfinite(teacher_score[labels == 0])) and int(args.max_teacher_batches) == 0:
        raise RuntimeError("Formal Teacher cache has non-finite negative scores")

    return TeacherArtifacts(
        labels=labels,
        vids=np.asarray(dataset.data_list),
        clip_start_frames=clip_start,
        clip_end_frames=clip_end,
        original_toa_frames=np.asarray(dataset.toas, dtype=np.int32),
        cur_times=cur_times,
        valid_mask=valid_mask,
        raw_frame_indices=raw_frames,
        teacher_score=teacher_score,
        candidate_mask=candidate,
        difficulty=difficulty,
    )


def save_teacher_cache(
    path: str,
    artifacts: TeacherArtifacts,
    args: argparse.Namespace,
    stage1_checkpoint_path: str,
    cfg: EasyDict,
    drive_checkpoint: str,
    formal_complete: bool,
) -> None:
    metadata = {
        "stage": "paper_stage2_frozen_teacher_scoring",
        "stage1_checkpoint": os.path.abspath(stage1_checkpoint_path),
        "drive_checkpoint": os.path.abspath(drive_checkpoint),
        "dataset": os.path.abspath(cfg.ENV.data_path),
        "split": "training",
        "teacher_modules": [
            "shared_accident_state_encoder",
            "future3",
            "risk_tcn",
            "interval",
        ],
        "teacher_all_parameters_frozen": True,
        "teacher_score_definition": "future3_prob (p_3s^tea)",
        "interval_output_used_for_candidate_score": False,
        "candidate_definition": "video_label==0 & valid & future3_prob>=delta_HN",
        "candidate_threshold": float(args.candidate_threshold),
        "difficulty_definition": "clip((future3_prob-delta_HN)/(1-delta_HN+eps),0,1)",
        "qwen_not_run_in_teacher_phase": True,
        "split_definition": "retain every explicit training clip row",
        "raw_frame_mapping": "clip_start + time_index * step_size * frame_interval",
        "formal_complete": bool(formal_complete),
        "provenance": semantic_provenance(stage1_checkpoint=stage1_checkpoint_path,
            drive_checkpoint=drive_checkpoint,config=cfg._config_path,
            dataset=cfg.ENV.data_path,visual_checkpoint=cfg.ENV.env_model),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path,
        gt_labels=artifacts.labels,
        vids=artifacts.vids,
        clip_start_frames=artifacts.clip_start_frames,
        clip_end_frames=artifacts.clip_end_frames,
        original_toa_frames=artifacts.original_toa_frames,
        cur_times=artifacts.cur_times,
        valid_mask=artifacts.valid_mask,
        raw_frame_indices=artifacts.raw_frame_indices,
        teacher_future3_prob=artifacts.teacher_score,
        teacher_score=artifacts.teacher_score,
        teacher_candidate_mask=artifacts.candidate_mask.astype(np.float32),
        teacher_difficulty=artifacts.difficulty,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )


def load_teacher_cache(path: str) -> tuple[TeacherArtifacts, dict]:
    loaded = np.load(path, allow_pickle=True)
    required = {
        "gt_labels",
        "vids",
        "clip_start_frames",
        "clip_end_frames",
        "original_toa_frames",
        "cur_times",
        "valid_mask",
        "raw_frame_indices",
        "teacher_future3_prob",
        "teacher_score",
        "teacher_candidate_mask",
        "teacher_difficulty",
        "metadata",
    }
    missing = sorted(required - set(loaded.files))
    if missing:
        raise RuntimeError(f"Teacher cache missing keys: {missing}")
    metadata = json.loads(str(np.asarray(loaded["metadata"]).item()))
    score = np.asarray(loaded["teacher_score"], dtype=np.float32)
    future3 = np.asarray(loaded["teacher_future3_prob"], dtype=np.float32)
    finite = np.isfinite(score) & np.isfinite(future3)
    if np.any(np.abs(score[finite] - future3[finite]) > 1e-7):
        raise RuntimeError("Teacher score is not identical to frozen Future-3s probability")
    return TeacherArtifacts(
        labels=np.asarray(loaded["gt_labels"], dtype=np.int64),
        vids=np.asarray(loaded["vids"]),
        clip_start_frames=np.asarray(loaded["clip_start_frames"], dtype=np.int32),
        clip_end_frames=np.asarray(loaded["clip_end_frames"], dtype=np.int32),
        original_toa_frames=np.asarray(loaded["original_toa_frames"], dtype=np.int32),
        cur_times=np.asarray(loaded["cur_times"], dtype=np.float32),
        valid_mask=np.asarray(loaded["valid_mask"], dtype=np.float32),
        raw_frame_indices=np.asarray(loaded["raw_frame_indices"], dtype=np.int32),
        teacher_score=score,
        candidate_mask=np.asarray(loaded["teacher_candidate_mask"]) > 0,
        difficulty=np.asarray(loaded["teacher_difficulty"], dtype=np.float32),
    ), metadata


def _parse_qwen_boolean(text: str) -> bool:
    text = str(text or "").strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except Exception:
            continue
        if isinstance(value, dict) and set(value.keys()) == {"usable"}:
            usable = value["usable"]
            if isinstance(usable, bool):
                return usable
    # Fail closed: uncertain/unparseable VLM output is not used as extra supervision.
    return False


def load_qwen_model(args: argparse.Namespace):
    try:
        from transformers import AutoProcessor
        try:
            # Native Transformers class for Qwen3-VL.
            from transformers import Qwen3VLForConditionalGeneration as QwenModelClass
        except ImportError:
            # Compatibility fallback for environments where the model is only
            # registered through the generic image-text auto class.
            from transformers import AutoModelForImageTextToText as QwenModelClass
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(
            "Qwen3-VL dependencies are unavailable. Install a Transformers version that supports "
            f"Qwen3-VL and Pillow. Original error: {error}"
        ) from error

    processor = AutoProcessor.from_pretrained(args.qwen_model_path, trust_remote_code=True)
    model_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if str(args.device).startswith("cuda"):
        if torch.cuda.is_bf16_supported():
            model_kwargs["dtype"] = torch.bfloat16
        else:
            model_kwargs["dtype"] = torch.float16
    model = QwenModelClass.from_pretrained(args.qwen_model_path, **model_kwargs)
    model = model.to(args.device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return processor, model


def qwen_single_frame(
    image_path: str,
    args: argparse.Namespace,
    processor,
    model,
) -> tuple[bool, str]:
    try:
        from PIL import Image
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"Pillow is required for Qwen3-VL input: {error}") from error
    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": BINARY_PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(args.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=int(args.qwen_max_new_tokens),
            do_sample=False,
        )
    decoded = processor.batch_decode(
        output_ids[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
    )[0]
    return _parse_qwen_boolean(decoded), decoded


def extract_raw_frame(
    dataset_root: str,
    vid: str,
    raw_frame: int,
    output_path: str,
) -> None:
    try:
        import cv2
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"OpenCV/cv2 is required for frame extraction: {error}") from error
    normalized = str(vid).replace("\\", "/")
    video_path = os.path.join(dataset_root, "training", "rgb_videos", normalized + ".avi")
    if not os.path.isfile(video_path):
        # Some copies may use MP4; support it without changing semantic mapping.
        mp4 = os.path.splitext(video_path)[0] + ".mp4"
        if os.path.isfile(mp4):
            video_path = mp4
        else:
            raise FileNotFoundError(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open raw video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(raw_frame))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read {video_path} raw frame {raw_frame}")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if not cv2.imwrite(output_path, frame):
        raise RuntimeError(f"Failed to write extracted frame: {output_path}")


def load_reused_qwen(path: str) -> dict[tuple[str, int], dict]:
    records: dict[tuple[str, int], dict] = {}
    if not path:
        return records
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (str(record["vid"]), int(record["raw_frame_index"]))
            if key in records: raise ValueError('Duplicate reused Qwen frame')
            if type(record.get('qwen_usable')) is not bool:
                raise ValueError('Reused Qwen usable must be a JSON boolean')
            for field in ['qwen_prompt_sha256','qwen_model_identity','image_sha256']:
                if not record.get(field): raise ValueError('Unverified reused Qwen record: '+field)
            records[key] = record
    return records


def qwen_model_identity(path):
    root = Path(path)
    if not root.is_dir():
        raise ValueError('Use a pinned local Qwen model directory for reproducible supervision')
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ['.json','.safetensors','.bin','.jinja'])
    if not files: raise ValueError('Qwen model identity files missing')
    payload = {p.relative_to(root).as_posix():sha256(p) for p in files}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def build_semantic_cache(
    artifacts: TeacherArtifacts,
    cfg: EasyDict,
    args: argparse.Namespace,
    teacher_cache_path: str,
) -> tuple[str, dict]:
    occurrences = candidate_occurrences(artifacts.candidate_mask)
    grouped = unique_frame_keys(
        occurrences,
        artifacts.vids,
        artifacts.clip_start_frames,
        int(cfg.ENV.frame_interval),
        int(cfg.ENV.step_size),
    )
    # Internal consistency with cached raw-frame mapping.
    for (vid, raw_frame), members in grouped.items():
        for video_index, time_index in members:
            if str(artifacts.vids[video_index]) != str(vid):
                raise RuntimeError("Qwen raw-frame grouping vid mismatch")
            if int(artifacts.raw_frame_indices[video_index, time_index]) != int(raw_frame):
                raise RuntimeError("Qwen raw-frame mapping mismatch")

    unique_keys = list(grouped.keys())
    # Formal runs process every threshold candidate.  Smoke truncation, when
    # explicitly requested, uses the highest-score unique raw frames only.
    if int(args.max_qwen_frames) > 0:
        def group_score(key: tuple[str, int]) -> float:
            return max(
                float(artifacts.teacher_score[i, t])
                for i, t in grouped[key]
            )
        unique_keys = sorted(unique_keys, key=lambda key: (-group_score(key), key[0], key[1]))[
            : int(args.max_qwen_frames)
        ]
    else:
        unique_keys = sorted(unique_keys, key=lambda key: (key[0], key[1]))

    reused = load_reused_qwen(args.reuse_qwen_jsonl)
    model_identity = qwen_model_identity(args.qwen_model_path) if not args.dry_run_keep_all else 'DRY_RUN'
    prompt_identity = hashlib.sha256(BINARY_PROMPT.encode('utf-8')).hexdigest()
    processor = model = None
    if not args.dry_run_keep_all:
        processor, model = load_qwen_model(args)

    annotations_path = os.path.join(args.output_dir, "qwen_frame_annotations.jsonl")
    semantic_mask = np.zeros_like(artifacts.difficulty, dtype=np.float32)
    processed_occurrences = 0
    usable_unique = 0
    with open(annotations_path, "w", encoding="utf-8") as handle:
        iterator = unique_keys
        if not args.no_progress:
            iterator = tqdm(iterator, total=len(unique_keys), desc="stage2 Qwen single-frame")
        for ordinal, key in enumerate(iterator):
            vid, raw_frame = key
            members = grouped[key]
            reused_record = reused.get(key)
            extracted_path = ""
            image_identity = ''
            if reused_record is not None or not args.dry_run_keep_all:
                safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(vid))
                extracted_path = os.path.join(args.output_dir,'extracted_frames',f'{safe_vid}_frame_{int(raw_frame):06d}.jpg')
                extract_raw_frame(cfg.ENV.data_path,vid,raw_frame,extracted_path)
                image_identity = sha256(extracted_path)
            if reused_record is not None:
                if (reused_record['qwen_prompt_sha256'] != prompt_identity or
                    reused_record['qwen_model_identity'] != model_identity or
                    reused_record['image_sha256'] != image_identity or
                    _parse_qwen_boolean(reused_record.get('raw_qwen_response','')) != reused_record['qwen_usable']):
                    raise ValueError('Reused Qwen image/prompt/model/response differs')
                usable = bool(reused_record.get("qwen_usable", False))
                raw_response = str(reused_record.get("raw_qwen_response", ""))
                reused_flag = True
            elif args.dry_run_keep_all:
                usable = True
                raw_response = '{"usable": true}'
                reused_flag = False
            else:
                safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(vid))
                extracted_path = os.path.join(
                    args.output_dir,
                    "extracted_frames",
                    f"{safe_vid}_frame_{int(raw_frame):06d}.jpg",
                )
                usable, raw_response = qwen_single_frame(
                    extracted_path, args, processor, model
                )
                reused_flag = False

            if usable:
                usable_unique += 1
                for video_index, time_index in members:
                    semantic_mask[video_index, time_index] = 1.0
            processed_occurrences += len(members)

            record = {
                "vid": str(vid),
                "raw_frame_index": int(raw_frame),
                "qwen_usable": bool(usable),
                "qwen_prompt_sha256": prompt_identity,
                "qwen_model_identity": model_identity,
                "image_sha256": image_identity,
                "raw_qwen_response": raw_response,
                "occurrence_count": int(len(members)),
                "occurrences": [[int(i), int(t)] for i, t in members],
                "qwen_input": "single_current_frame_only",
                "qwen_receives_label": False,
                "qwen_receives_teacher_score": False,
                "qwen_receives_toa": False,
                "qwen_receives_history": False,
                "qwen_receives_future": False,
                "reused_annotation": bool(reused_flag),
                "image_path": extracted_path if args.keep_extracted_frames else "",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if extracted_path and not args.keep_extracted_frames:
                try:
                    os.remove(extracted_path)
                except OSError:
                    pass

    if model is not None:
        del model
    if processor is not None:
        del processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hard_weight = build_hard_negative_weight(
        artifacts.candidate_mask,
        semantic_mask,
        artifacts.difficulty,
    )
    hard_mask = (
        artifacts.candidate_mask.astype(np.float32) * semantic_mask
    ).astype(np.float32)
    if np.any(hard_mask[artifacts.labels == 1] > 0):
        raise RuntimeError("Stage-2 semantic cache contains accident-video hard negatives")
    if np.any(hard_weight < 0) or np.any(hard_weight > 1.0 + 1e-6):
        raise RuntimeError("Stage-2 w_HN is outside [0,1]")

    complete_coverage = processed_occurrences == len(occurrences)
    formal = (
        complete_coverage
        and not bool(args.dry_run_keep_all)
        and int(args.max_qwen_frames) == 0
        and bool(args._teacher_formal_complete)
        and np.isfinite(artifacts.teacher_score[artifacts.labels == 0]).all()
    )
    metadata = {
        "stage": "paper_stage2_offline_semantic_hard_negative_supervision",
        "teacher_cache": os.path.abspath(teacher_cache_path),
        "schema": "paper_semantic_hn_v2",
        "teacher_cache_sha256": sha256(teacher_cache_path),
        "teacher_formal_complete": bool(args._teacher_formal_complete),
        "provenance": semantic_provenance(stage1_checkpoint=args.stage1_checkpoint,
            drive_checkpoint=args._drive_checkpoint,config=cfg._config_path,
            dataset=cfg.ENV.data_path,visual_checkpoint=cfg.ENV.env_model),
        "teacher_score_definition": "future3_prob (p_3s^tea)",
        "candidate_threshold": float(args.candidate_threshold),
        "candidate_selection": "all valid training negatives with future3_prob>=delta_HN",
        "topk_filter": False,
        "per_clip_candidate_cap": False,
        "per_raw_video_candidate_cap": False,
        "minimum_frame_gap_filter": False,
        "qwen_model": str(args.qwen_model_path),
        "qwen_model_identity": model_identity,
        "qwen_input": "single_current_frame_only",
        "qwen_prompt_sha256": hashlib.sha256(BINARY_PROMPT.encode("utf-8")).hexdigest(),
        "qwen_receives_label": False,
        "qwen_receives_teacher_score": False,
        "qwen_receives_toa": False,
        "qwen_receives_history": False,
        "qwen_receives_future": False,
        "qwen_raw_frame_dedup_only": True,
        "qwen_raw_frame_dedup_changes_training_occurrences": False,
        "weight_definition": "I[candidate] * semantic_mask * clip((score-delta)/(1-delta+eps),0,1)",
        "candidate_occurrences": int(len(occurrences)),
        "unique_candidate_raw_frames": int(len(grouped)),
        "processed_unique_raw_frames": int(len(unique_keys)),
        "processed_candidate_occurrences": int(processed_occurrences),
        "usable_unique_raw_frames": int(usable_unique),
        "hard_negative_occurrences": int(hard_mask.sum()),
        "complete_candidate_coverage": bool(complete_coverage),
        "dry_run_keep_all": bool(args.dry_run_keep_all),
        "formal_semantic_cache": bool(formal),
    }
    cache_path = os.path.join(args.output_dir, "semantic_hard_negative_cache_train.npz")
    np.savez_compressed(
        cache_path,
        hard_negative_mask=hard_mask,
        hard_negative_weight=hard_weight,
        semantic_mask=semantic_mask,
        qwen_usable_mask=semantic_mask,
        teacher_candidate_mask=artifacts.candidate_mask.astype(np.float32),
        teacher_future3_prob=artifacts.teacher_score,
        teacher_score=artifacts.teacher_score,
        teacher_difficulty=artifacts.difficulty,
        gt_labels=artifacts.labels,
        vids=artifacts.vids,
        clip_start_frames=artifacts.clip_start_frames,
        raw_frame_indices=artifacts.raw_frame_indices,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return cache_path, metadata


def write_json(path: str, payload: Mapping[str, object]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, ensure_ascii=False)


def preflight(
    args: argparse.Namespace,
    cfg: EasyDict,
    dataset: PaperStage1DADA2KS,
    env: DashCamEnv,
    stage1_checkpoint: Mapping[str, object],
) -> None:
    if not (0.0 <= float(args.candidate_threshold) < 1.0):
        raise ValueError("candidate_threshold must satisfy 0 <= threshold < 1")
    if int(args.batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if int(args.max_teacher_batches) > 0 and not args.allow_incomplete_teacher_cache:
        raise RuntimeError(
            "--max_teacher_batches creates an incomplete smoke cache; also pass --allow_incomplete_teacher_cache."
        )
    if int(args.max_qwen_frames) > 0 and not args.allow_incomplete_semantic_cache:
        raise RuntimeError(
            "--max_qwen_frames creates an incomplete smoke cache; also pass --allow_incomplete_semantic_cache."
        )
    if not args.allow_nonstandard_protocol:
        sampled = len(range(dataset.clips[0][0], dataset.clips[0][1] + 1, dataset.interval))
        steps = (sampled - int(env.len_clip) + 1) // int(env.step_size)
        if steps != EXPECTED_STEPS:
            raise RuntimeError(f"Formal Stage 2 expects {EXPECTED_STEPS} steps, got {steps}")
        if int(env.len_clip) != 1:
            raise RuntimeError("Formal Qwen single-current-frame protocol expects env.len_clip == 1")
        if int(stage1_checkpoint.get("paper_target_batch_size", 32)) != 32:
            raise RuntimeError("Unexpected Stage-1 paper_target_batch_size")
    if abs(float(args.candidate_threshold) - DEFAULT_DELTA_HN) > 1e-12:
        print(
            "WARNING: candidate threshold differs from the paper main setting delta_HN=0.4. "
            "This is allowed for sensitivity experiments but should not be used for the main run."
        )


def preflight_reused_teacher_cache(
    artifacts: TeacherArtifacts,
    metadata: Mapping[str, object],
    args: argparse.Namespace,
    rows=None,
) -> None:
    if artifacts.teacher_score.shape != artifacts.valid_mask.shape:
        raise RuntimeError("Reused Teacher score/valid-mask shape mismatch")
    if metadata.get('formal_complete') is True and not np.isfinite(artifacts.teacher_score[artifacts.labels==0]).all():
        raise ValueError('Formal teacher cache has unscored negative positions')
    if artifacts.teacher_score.shape[0] != artifacts.labels.shape[0]:
        raise RuntimeError("Reused Teacher row count mismatch")
    if not args.allow_nonstandard_protocol:
        if artifacts.teacher_score.shape != (len(artifacts.labels), EXPECTED_STEPS):
            raise RuntimeError(
                f"Teacher cache must have one {EXPECTED_STEPS}-step row per listed clip; "
                f"got {artifacts.teacher_score.shape}"
            )
    if rows is not None:
        expected = {
            'vids': [r[0] for r in rows], 'labels': [r[1] for r in rows],
            'clip_start_frames': [r[2] for r in rows],
            'clip_end_frames': [r[3] for r in rows],
            'original_toa_frames': [r[4] for r in rows],
        }
        for name, values in expected.items():
            if not np.array_equal(getattr(artifacts, name), values):
                raise ValueError('Teacher cache/user manifest mismatch: ' + name)
    cached_threshold = float(metadata.get("candidate_threshold", args.candidate_threshold))
    if abs(cached_threshold - float(args.candidate_threshold)) > 1e-12:
        raise RuntimeError(
            f"Reused Teacher cache threshold={cached_threshold} but CLI threshold={args.candidate_threshold}. "
            "Regenerate the Teacher cache or use the matching threshold."
        )
    expected_candidate = build_candidate_mask(
        artifacts.labels, artifacts.valid_mask, artifacts.teacher_score, cached_threshold
    )
    if not np.array_equal(expected_candidate, artifacts.candidate_mask):
        raise RuntimeError("Reused Teacher candidate mask does not match Future-3s threshold equation")
    expected_difficulty = compute_teacher_difficulty(
        artifacts.teacher_score, artifacts.candidate_mask, cached_threshold
    )
    if not np.allclose(expected_difficulty, artifacts.difficulty, atol=1e-7):
        raise RuntimeError("Reused Teacher difficulty does not match Equation (5)")


def main() -> None:
    args = parse_args()
    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        raise FileExistsError('Use a new Stage2 output directory')
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    if not (0.0 <= float(args.candidate_threshold) < 1.0):
        raise ValueError("candidate_threshold must satisfy 0 <= threshold < 1")
    if int(args.max_teacher_batches) > 0 and not args.allow_incomplete_teacher_cache:
        raise RuntimeError(
            "--max_teacher_batches creates an incomplete smoke cache; also pass --allow_incomplete_teacher_cache."
        )
    if int(args.max_qwen_frames) > 0 and not args.allow_incomplete_semantic_cache:
        raise RuntimeError(
            "--max_qwen_frames creates an incomplete smoke cache; also pass --allow_incomplete_semantic_cache."
        )

    device = torch.device(args.device)
    stage1_checkpoint_path = _resolve_path(args.stage1_checkpoint)
    if not os.path.isfile(stage1_checkpoint_path):
        raise FileNotFoundError(stage1_checkpoint_path)
    stage1_checkpoint = _load_torch_checkpoint(stage1_checkpoint_path, "cpu")
    stage = str(stage1_checkpoint.get("stage", ""))
    if stage1_checkpoint.get('debug_run') and not args.allow_nonstandard_protocol:
        raise ValueError('Debug Stage1 weights are not a formal teacher initialization')
    if stage != "paper_stage1_time_risk_initialization_raw_video":
        raise RuntimeError(
            f"Stage 2 requires a formal raw-video Stage-1 checkpoint, got stage={stage!r}"
        )
    cfg = load_runtime_config(args, stage1_checkpoint, device)

    if args.reuse_teacher_cache:
        teacher_cache_path = _resolve_path(args.reuse_teacher_cache)
        if not os.path.isfile(teacher_cache_path):
            raise FileNotFoundError(teacher_cache_path)
        artifacts, teacher_metadata = load_teacher_cache(teacher_cache_path)
        from datasets.split_lists import read_clip_list
        manifest_rows = read_clip_list(Path(cfg.ENV.data_path)/'training/training.txt')
        preflight_reused_teacher_cache(artifacts, teacher_metadata, args, manifest_rows)
        expected = semantic_provenance(stage1_checkpoint=stage1_checkpoint_path,
            drive_checkpoint=_resolve_path(_stage1_value(args.drive_checkpoint,stage1_checkpoint,'drive_checkpoint')),
            config=cfg._config_path,dataset=cfg.ENV.data_path,visual_checkpoint=cfg.ENV.env_model)
        if teacher_metadata.get('provenance') != expected:
            raise ValueError('Reused teacher cache lacks matching initialization/data provenance')
        formal_teacher_complete = bool(teacher_metadata.get("formal_complete", False))
        drive_checkpoint = str(teacher_metadata.get("drive_checkpoint", stage1_checkpoint.get("drive_checkpoint", "")))
        print(f"reused_teacher_cache={teacher_cache_path}")
        print(f"teacher_candidate_occurrences={int(artifacts.candidate_mask.sum())}")
    else:
        env = DashCamEnv(cfg.ENV, device=device)
        env.set_model(pretrained=True, weight_file=cfg.ENV.env_model)
        env.observe_model.requires_grad_(False); env.observe_model.eval()
        cfg.ENV.output_shape = env.output_shape
        dataset = build_training_dataset(cfg)
        preflight(args, cfg, dataset, env, stage1_checkpoint)

        print(f"stage2_training_rows={len(dataset)}")
        labels_np = np.asarray(dataset.labels, dtype=np.int64)
        print(f"stage2_negative_rows={int(np.sum(labels_np == 0))}")
        print("teacher_score_definition=future3_prob")
        print(f"candidate_threshold={float(args.candidate_threshold):.6f}")

        agent, risk_model, drive_checkpoint = restore_frozen_teacher(
            cfg, stage1_checkpoint, args, device
        )
        artifacts = score_frozen_teacher(
            cfg, dataset, agent, risk_model, env, args
        )
        formal_teacher_complete = int(args.max_teacher_batches) == 0
        teacher_cache_path = os.path.join(args.output_dir, "frozen_teacher_train.npz")
        save_teacher_cache(
            teacher_cache_path,
            artifacts,
            args,
            stage1_checkpoint_path,
            cfg,
            drive_checkpoint,
            formal_teacher_complete,
        )

        candidate_count = int(artifacts.candidate_mask.sum())
        finite_negative = int(np.isfinite(artifacts.teacher_score[artifacts.labels == 0]).sum())
        print(f"teacher_negative_positions_scored={finite_negative}")
        print(f"teacher_candidate_occurrences={candidate_count}")
        print(f"teacher_cache={teacher_cache_path}")

        # Free raw-video Teacher GPU memory before Qwen3-VL.
        del risk_model
        del agent
        del env
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    candidate_count = int(artifacts.candidate_mask.sum())
    stage2_config = {
        "source_snapshot": source_snapshot(),
        "stage1_checkpoint": os.path.abspath(stage1_checkpoint_path),
        "drive_checkpoint": os.path.abspath(drive_checkpoint) if drive_checkpoint else "",
        "dataset": os.path.abspath(cfg.ENV.data_path),
        "config": os.path.abspath(cfg._config_path),
        "candidate_threshold": float(args.candidate_threshold),
        "teacher_score_definition": "future3_prob (p_3s^tea)",
        "teacher_candidate_count": candidate_count,
        "teacher_cache": os.path.abspath(teacher_cache_path),
        "teacher_cache_formal_complete": bool(formal_teacher_complete),
        "qwen_model": str(args.qwen_model_path),
        "qwen_input": "single_current_frame_only",
        "qwen_prompt": BINARY_PROMPT,
    }
    write_json(os.path.join(args.output_dir, "stage2_config.json"), stage2_config)

    if args.teacher_only:
        print("stage2_teacher_only=True")
        return
    if not formal_teacher_complete and not args.allow_incomplete_semantic_cache:
        raise RuntimeError(
            "Refusing to build a semantic cache from an incomplete Teacher smoke cache unless "
            "--allow_incomplete_semantic_cache is set."
        )

    args._teacher_formal_complete = formal_teacher_complete
    args._drive_checkpoint = drive_checkpoint
    semantic_cache_path, semantic_metadata = build_semantic_cache(
        artifacts, cfg, args, teacher_cache_path
    )
    print(f"semantic_cache={semantic_cache_path}")
    print(f"semantic_cache_formal={semantic_metadata['formal_semantic_cache']}")
    print(f"unique_candidate_raw_frames={semantic_metadata['unique_candidate_raw_frames']}")
    print(f"hard_negative_occurrences={semantic_metadata['hard_negative_occurrences']}")
    if not semantic_metadata["formal_semantic_cache"]:
        print(
            "WARNING: semantic cache is smoke/incomplete and must not be used for formal Stage-3 training."
        )


if __name__ == "__main__":
    main()
