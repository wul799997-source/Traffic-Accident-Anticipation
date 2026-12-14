from __future__ import annotations
from typing import Dict,Iterable,Mapping,Sequence
import numpy as np
import torch
import math
from sklearn.metrics import average_precision_score,roc_auc_score
def _safe_auc(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target).reshape(-1)
    score = np.asarray(score).reshape(-1)
    finite = np.isfinite(target) & np.isfinite(score)
    target = target[finite]
    score = score[finite]
    if target.size == 0 or np.unique(target).size < 2:
        return float("nan")
    return float(roc_auc_score(target, score))


def _safe_ap(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target).reshape(-1)
    score = np.asarray(score).reshape(-1)
    finite = np.isfinite(target) & np.isfinite(score)
    target = target[finite]
    score = score[finite]
    if target.size == 0 or np.unique(target).size < 2:
        return float("nan")
    return float(average_precision_score(target, score))


def evaluate_predictions(
    warning_scores: np.ndarray,
    future3_scores: np.ndarray,
    data: Mapping[str, np.ndarray],
    *,
    threshold: float = 0.5,
    interval_scores: np.ndarray | None = None,
    future3_aux_scores: np.ndarray | None = None,
    tcn_scores: np.ndarray | None = None,
) -> Dict[str, float]:
    """Paper-defined mTTA, AP, P/R, v-AUC, f-AUC, and Future-3s AUC."""

    warning_scores = np.asarray(warning_scores, dtype=np.float32)
    future3_scores = np.asarray(future3_scores, dtype=np.float32)
    expected = np.asarray(data["cur_times"]).shape
    if warning_scores.shape != expected or future3_scores.shape != expected:
        raise RuntimeError(
            f"Prediction shape mismatch: expected {expected}, got "
            f"{warning_scores.shape}/{future3_scores.shape}"
        )

    labels = np.asarray(data["gt_labels"]).reshape(-1).astype(np.int64)
    # Raw-video Stage 3 supplies integral 30-fps deltas. Preserve closed
    # interval boundaries while keeping legacy callers' precision unchanged.
    time_dtype = np.float64 if "delta_frames" in data else np.float32
    toas = np.asarray(data["toas"]).reshape(-1).astype(time_dtype)
    cur_times = np.asarray(data["cur_times"], dtype=time_dtype)
    valid = np.asarray(data["valid_mask"], dtype=np.float32) > 0
    delta = toas[:, None] - cur_times
    if "delta_frames" in data:
        delta = np.asarray(data["delta_frames"], dtype=np.int64) / 30.0
        if delta.shape != expected:
            raise ValueError("delta_frames shape does not match predictions")
    eval_mask = valid & ((labels[:, None] == 0) | (delta > 0.0))
    warning_target = np.broadcast_to(labels[:, None], expected).astype(np.int64)
    future_target = (
        (labels[:, None] == 1) & (delta > 0.0) & (delta <= 3.0)
    ).astype(np.int64)

    flat_warning_target = warning_target[eval_mask]
    flat_warning_score = warning_scores[eval_mask]
    binary = flat_warning_score >= float(threshold)
    tp = int(np.count_nonzero(binary & (flat_warning_target == 1)))
    fp = int(np.count_nonzero(binary & (flat_warning_target == 0)))
    fn = int(np.count_nonzero((~binary) & (flat_warning_target == 1)))
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0

    video_scores = []
    video_targets = []
    tta_values = []
    for index, label in enumerate(labels):
        positions = np.where(eval_mask[index])[0]
        if positions.size:
            video_scores.append(float(np.max(warning_scores[index, positions])))
            video_targets.append(int(label))
        if int(label) == 1:
            pre_positions = positions[cur_times[index, positions] < float(toas[index])]
            triggered = pre_positions[warning_scores[index, pre_positions] >= float(threshold)]
            if triggered.size:
                first = int(triggered[0])
                tta_values.append(max(float(toas[index] - cur_times[index, first]), 0.0))

    safe_mask = valid & (labels[:, None] == 0)
    preaccident_mask = valid & (labels[:, None] == 1) & (delta > 0.0)
    near3_mask = preaccident_mask & (delta <= 3.0)
    safe_scores = warning_scores[safe_mask]
    preaccident_scores = warning_scores[preaccident_mask]
    near3_scores = warning_scores[near3_mask]
    mean_safe = float(np.mean(safe_scores)) if safe_scores.size else float("nan")
    mean_preaccident = (
        float(np.mean(preaccident_scores)) if preaccident_scores.size else float("nan")
    )
    mean_near3 = float(np.mean(near3_scores)) if near3_scores.size else float("nan")

    metrics = {
        "mTTA@0.5": float(np.mean(tta_values)) if tta_values else 0.0,
        "AP": _safe_ap(flat_warning_target, flat_warning_score),
        "precision@0.5": precision,
        "recall@0.5": recall,
        "v-AUC": _safe_auc(np.asarray(video_targets), np.asarray(video_scores)),
        "f-AUC": _safe_auc(flat_warning_target, flat_warning_score),
        "Future-3s AUC": _safe_auc(future_target[eval_mask], future3_scores[eval_mask]),
        "Safe FPR@0.5": (
            float(np.mean(safe_scores >= float(threshold))) if safe_scores.size else float("nan")
        ),
        "Future-3s Warning Recall@0.5": (
            float(np.mean(near3_scores >= float(threshold))) if near3_scores.size else float("nan")
        ),
        "Pre-accident Warning Recall@0.5": (
            float(np.mean(preaccident_scores >= float(threshold)))
            if preaccident_scores.size
            else float("nan")
        ),
        "Mean Safe Warning Score": mean_safe,
        "Mean Pre-accident Warning Score": mean_preaccident,
        "Mean Future-3s Warning Score": mean_near3,
        "Warning Score Gap (3s-Safe)": (
            mean_near3 - mean_safe
            if math.isfinite(mean_near3) and math.isfinite(mean_safe)
            else float("nan")
        ),
        "successful_warning_videos": float(len(tta_values)),
        "evaluated_videos": float(len(video_targets)),
    }

    if future3_aux_scores is not None:
        metrics["Aux Future-3s AUC"] = _safe_auc(
            future_target[eval_mask], np.asarray(future3_aux_scores)[eval_mask]
        )
    if tcn_scores is not None:
        metrics["TCN Future-3s AUC"] = _safe_auc(
            future_target[eval_mask], np.asarray(tcn_scores)[eval_mask]
        )
    if interval_scores is not None:
        # interval_scores is now pi_int: a three-class conditional Softmax
        # distribution.  Evaluate it only on y_3s=1 positions.
        interval_scores = np.asarray(interval_scores, dtype=np.float32)
        if interval_scores.shape != expected + (3,):
            raise RuntimeError(
                f"interval_scores shape must be {expected + (3,)}, got {interval_scores.shape}"
            )

        conditional_mask = eval_mask & (future_target > 0)
        interval_class = np.full(expected, -1, dtype=np.int64)
        interval_class[(labels[:, None] == 1) & (delta > 0.0) & (delta <= 1.0)] = 0
        interval_class[(labels[:, None] == 1) & (delta > 1.0) & (delta <= 2.0)] = 1
        interval_class[(labels[:, None] == 1) & (delta > 2.0) & (delta <= 3.0)] = 2

        if np.any(conditional_mask):
            cls = interval_class[conditional_mask]
            prob = interval_scores[conditional_mask]
            pred = np.argmax(prob, axis=-1)
            metrics["Interval Accuracy"] = float(np.mean(pred == cls))
            chosen = np.clip(prob[np.arange(prob.shape[0]), cls], 1e-8, 1.0)
            metrics["Interval NLL"] = float(-np.mean(np.log(chosen)))

            interval_aucs = []
            for k in range(3):
                one_vs_rest = (cls == k).astype(np.int64)
                auc = _safe_auc(one_vs_rest, prob[:, k])
                interval_aucs.append(auc)
                metrics[f"Interval-{k + 1} AUC"] = auc
            finite_values = [value for value in interval_aucs if math.isfinite(value)]
            metrics["Interval macro AUC"] = (
                float(np.mean(finite_values)) if finite_values else float("nan")
            )
        else:
            metrics["Interval Accuracy"] = float("nan")
            metrics["Interval NLL"] = float("nan")
            for k in range(3):
                metrics[f"Interval-{k + 1} AUC"] = float("nan")
            metrics["Interval macro AUC"] = float("nan")
    return metrics

