#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from datasets.semantic_protocol import build_candidate_mask, build_hard_negative_weight, candidate_occurrences, compute_teacher_difficulty, raw_frame_index, unique_frame_keys


def test_candidate_score_and_weight_protocol() -> None:
    labels = np.asarray([0, 1], dtype=np.int64)
    valid = np.ones((2, 3), dtype=np.float32)
    # This stands for the frozen Teacher's Future-3s probability.  The Stage-2
    # protocol must consume this scalar directly, not an interval maximum.
    future3 = np.asarray([[0.39, 0.40, 0.70], [0.99, 0.99, 0.99]], dtype=np.float32)
    candidate = build_candidate_mask(labels, valid, future3, 0.4)
    expected = np.asarray([[False, True, True], [False, False, False]])
    assert np.array_equal(candidate, expected)

    difficulty = compute_teacher_difficulty(future3, candidate, 0.4)
    assert difficulty[0, 1] == 0.0
    assert 0.49 < float(difficulty[0, 2]) < 0.51
    assert np.all(difficulty[1] == 0.0)

    semantic = np.asarray([[0, 1, 1], [0, 0, 0]], dtype=np.float32)
    weight = build_hard_negative_weight(candidate, semantic, difficulty)
    assert np.all(weight[~candidate] == 0.0)
    assert np.isclose(weight[0, 2], difficulty[0, 2])


def test_exact_raw_frame_mapping_and_qwen_dedup() -> None:
    # Shifted clip: the current candidate frame is relative to clip_start, not
    # raw-video frame zero.
    assert raw_frame_index(50, 3, frame_interval=5, step_size=1) == 65

    candidate = np.asarray([[False, True], [True, False]], dtype=bool)
    occurrences = candidate_occurrences(candidate)
    vids = np.asarray(["1/002", "1/002"])
    # row0 t1 -> 0 + 5 = 5; row1 t0 -> 5 + 0 = 5, same raw frame.
    starts = np.asarray([0, 5], dtype=np.int32)
    grouped = unique_frame_keys(occurrences, vids, starts, frame_interval=5, step_size=1)
    assert list(grouped.keys()) == [("1/002", 5)]
    assert len(grouped[("1/002", 5)]) == 2


if __name__ == "__main__":
    test_candidate_score_and_weight_protocol()
    test_exact_raw_frame_mapping_and_qwen_dedup()
    print("PASS: Stage-2 teacher-score, candidate, raw-frame and w_HN protocol are correct.")
