#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/build_semantic_supervision.py"


def function_source(tree: ast.AST, name: str, text: str) -> str:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    raise AssertionError(f"missing function {name}")


def main() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(text)

    scorer = function_source(tree, "teacher_future3_forward", text)
    assert "model.future3" in scorer
    assert "interval_max" not in scorer
    assert "interval_scores" not in scorer
    assert "model.interval" not in scorer

    # Formal Stage 2 has no candidate-count heuristics.  The only truncation
    # switches are explicitly smoke-only and mark the cache incomplete.
    assert "candidate_topk" not in text
    assert "max_per_video" not in text
    assert "max_per_raw_video" not in text
    assert "min_frame_gap_per_raw_video" not in text
    assert "max_qwen_frames" in text
    assert "allow_incomplete_semantic_cache" in text

    # Qwen must receive only image + fixed prompt, never per-sample score/label/TOA.
    qwen = function_source(tree, "qwen_single_frame", text)
    assert '"type": "image"' in qwen
    assert "BINARY_PROMPT" in qwen
    assert "teacher_score" not in qwen
    assert "original_toa" not in qwen
    assert "gt_labels" not in qwen

    print("PASS: Stage-2 formal script statically uses Future-3s score and single-frame Qwen protocol.")


if __name__ == "__main__":
    main()
