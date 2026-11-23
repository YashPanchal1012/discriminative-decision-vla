"""
src/planning/json_parser.py

Robust JSON extraction utilities for Vision-Language Models (VLMs).
Handles:
  - Fenced Markdown code blocks (```json ... ```)
  - Balanced curly brace depth tracking
  - Trailing comma syntax errors (, } and , ])
  - Truncated generations (auto-closing strings, arrays, and dictionaries)
  - Schema normalization and regex fallback extraction for critical fields
"""

import json
import re
from typing import Dict, Any


def ensure_plan_keys(d: Dict[str, Any], raw_text: str = "") -> Dict[str, Any]:
    """
    Ensures that essential VLA semantic plan keys exist with valid fallbacks.
    Normalizes schema variations across model generations.
    """
    if not isinstance(d, dict):
        d = {}

    # 1. Normalize next_subgoal_intent
    if "next_subgoal_intent" not in d:
        for alias in ["proposed_subgoal", "subgoal", "intent", "action"]:
            if alias in d and d[alias]:
                d["next_subgoal_intent"] = d[alias]
                break

    if "next_subgoal_intent" not in d and raw_text:
        intent_match = re.search(r'"next_subgoal_intent"\s*:\s*"([^"]+)"', raw_text)
        if intent_match:
            d["next_subgoal_intent"] = intent_match.group(1).strip()
        else:
            for prim in [
                "APPROACH_PRE_GRASP",
                "DESCEND_TO_OBJECT",
                "GRASP_OBJECT",
                "LIFT_OBJECT",
                "HOLD_STABLE",
                "RECOVERY_REOPEN",
            ]:
                if prim in raw_text:
                    d["next_subgoal_intent"] = prim
                    break
            else:
                d["next_subgoal_intent"] = "APPROACH_PRE_GRASP"

    # Also keep proposed_subgoal synchronized for backwards compatibility
    if "proposed_subgoal" not in d and "next_subgoal_intent" in d:
        d["proposed_subgoal"] = d["next_subgoal_intent"]

    # 2. Normalize current_stage
    if "current_stage" not in d:
        for alias in ["manipulation_stage", "stage"]:
            if alias in d and d[alias]:
                d["current_stage"] = d[alias]
                break

    if "current_stage" not in d and raw_text:
        stage_match = re.search(r'"current_stage"\s*:\s*"([^"]+)"', raw_text)
        d["current_stage"] = stage_match.group(1).strip() if stage_match else "INITIAL"

    # 3. Normalize is_task_complete
    if "is_task_complete" not in d:
        if raw_text:
            complete_match = re.search(
                r'"is_task_complete"\s*:\s*(true|false)', raw_text, re.IGNORECASE
            )
            d["is_task_complete"] = (
                (complete_match.group(1).lower() == "true") if complete_match else False
            )
        else:
            d["is_task_complete"] = False

    # 4. Defaults for visual_state and reasoning
    if "visual_state" not in d:
        d["visual_state"] = {}
    if "reasoning" not in d:
        d["reasoning"] = {"raw": raw_text[:200] if raw_text else "No reasoning provided."}

    return d


def extract_json(raw_text: str) -> Dict[str, Any]:
    """
    Robustly extracts and parses JSON from model generation text.
    Uses multi-stage recovery:
      1. Direct parse
      2. Trailing comma cleanup
      3. Open quote and brace closure for truncated streams
      4. Regex field extraction as ultimate fallback
    """
    cleaned = raw_text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json")[1].split("```")[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```")[1].split("```")[0].strip()

    start_idx = cleaned.find("{")
    if start_idx == -1:
        start_idx = 0

    in_string = False
    escape = False
    brace_depth = 0
    root_end_idx = -1

    for i in range(start_idx, len(cleaned)):
        char = cleaned[i]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char == "{":
                brace_depth += 1
            elif char == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    root_end_idx = i
                    break

    if root_end_idx != -1:
        candidate = cleaned[start_idx : root_end_idx + 1]
    else:
        candidate = cleaned[start_idx:]

    # 1. Direct parse attempt
    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return ensure_plan_keys(data, raw_text)
    except Exception:
        pass

    # 2. Clean trailing commas: , \s* } -> } and , \s* ] -> ]
    sub = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        data = json.loads(sub)
        if isinstance(data, dict):
            return ensure_plan_keys(data, raw_text)
    except Exception:
        pass

    # 3. Handle truncated JSON by closing open quotes and braces
    in_string = False
    escape = False
    open_braces = []
    for char in sub:
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char in "{[":
                open_braces.append("}" if char == "{" else "]")
            elif char in "}]":
                if open_braces:
                    open_braces.pop()

    repaired = sub
    if in_string:
        repaired += '"'
    repaired = re.sub(r"[,:\s]+$", "", repaired)
    while open_braces:
        repaired += open_braces.pop()

    try:
        data = json.loads(repaired)
        if isinstance(data, dict):
            return ensure_plan_keys(data, raw_text)
    except Exception:
        pass

    # 4. Fallback: Regex extraction of critical fields
    print(f"[Planner Warning] JSON parse failed on raw output; extracting fields via regex...")
    return ensure_plan_keys({}, raw_text)
