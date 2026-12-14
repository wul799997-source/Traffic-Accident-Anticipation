"""Pure helpers for paper Stage 2 semantic hard-negative construction.

These utilities are intentionally independent of Qwen/DRIVE runtime dependencies so
that the candidate and weight semantics can be regression-tested cheaply.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def build_candidate_mask(
    labels: np.ndarray,
    valid_mask: np.ndarray,
    teacher_score: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Return the paper Stage-2 candidate mask.

    Candidates are *only* valid positions from video-level negative training clips
    whose frozen-teacher Future-3s score reaches ``threshold``.
    """
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    valid = np.asarray(valid_mask) > 0
    score = np.asarray(teacher_score, dtype=np.float32)
    if score.shape != valid.shape:
        raise ValueError(f"teacher_score shape {score.shape} != valid_mask {valid.shape}")
    if labels.shape[0] != score.shape[0]:
        raise ValueError("labels/video dimension mismatch")
    if not (0.0 <= float(threshold) < 1.0):
        raise ValueError("threshold must satisfy 0 <= threshold < 1")
    return valid & (labels[:, None] == 0) & np.isfinite(score) & (score >= float(threshold))


def compute_teacher_difficulty(
    teacher_score: np.ndarray,
    candidate_mask: np.ndarray,
    threshold: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Continuous difficulty in Eq. (5), zero outside the candidate mask."""
    score = np.asarray(teacher_score, dtype=np.float32)
    candidate = np.asarray(candidate_mask, dtype=bool)
    if score.shape != candidate.shape:
        raise ValueError("score/candidate shape mismatch")
    normalized = np.clip(
        (score - float(threshold)) / (1.0 - float(threshold) + float(eps)),
        0.0,
        1.0,
    )
    return np.where(candidate, normalized, 0.0).astype(np.float32)


def build_hard_negative_weight(
    candidate_mask: np.ndarray,
    semantic_mask: np.ndarray,
    teacher_difficulty: np.ndarray,
) -> np.ndarray:
    """Return ``w_HN = I[candidate] * m_HN * difficulty``."""
    candidate = np.asarray(candidate_mask, dtype=bool)
    semantic = np.asarray(semantic_mask, dtype=np.float32)
    difficulty = np.asarray(teacher_difficulty, dtype=np.float32)
    if not (candidate.shape == semantic.shape == difficulty.shape):
        raise ValueError("candidate/semantic/difficulty shape mismatch")
    if np.any((semantic != 0.0) & (semantic != 1.0)):
        raise ValueError("semantic_mask must be binary")
    weight = candidate.astype(np.float32) * semantic * difficulty
    return weight.astype(np.float32)


def raw_frame_index(
    clip_start_frame: int,
    time_index: int,
    frame_interval: int,
    step_size: int = 1,
) -> int:
    """Map an online sampled position to the exact raw-video frame.

    Stage 1 observes raw frames ``start + sampled_index * frame_interval`` and
    the environment advances by ``step_size`` sampled positions.  Stage 2 must
    add the clip start; using only ``cur_time * 30`` would incorrectly extract a
    frame relative to raw-video frame zero for shifted clips.
    """
    return int(clip_start_frame) + int(time_index) * int(step_size) * int(frame_interval)


def candidate_occurrences(candidate_mask: np.ndarray) -> list[tuple[int, int]]:
    """Deterministic row-major candidate occurrences."""
    return [(int(i), int(t)) for i, t in np.argwhere(np.asarray(candidate_mask, dtype=bool))]


def unique_frame_keys(
    occurrences: Iterable[tuple[int, int]],
    vids: np.ndarray,
    clip_start_frames: np.ndarray,
    frame_interval: int,
    step_size: int = 1,
) -> dict[tuple[str, int], list[tuple[int, int]]]:
    """Group candidate occurrences by the *same raw frame*.

    This optimization only deduplicates Qwen calls.  Every occurrence remains in
    the training cache, so the Stage-3 supervision is unchanged.
    """
    vids = np.asarray(vids)
    starts = np.asarray(clip_start_frames).reshape(-1)
    grouped: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for video_index, time_index in occurrences:
        vid = str(vids[int(video_index)])
        frame = raw_frame_index(
            int(starts[int(video_index)]),
            int(time_index),
            int(frame_interval),
            int(step_size),
        )
        grouped.setdefault((vid, frame), []).append((int(video_index), int(time_index)))
    return grouped
