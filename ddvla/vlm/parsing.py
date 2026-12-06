"""
Robust JSON extraction from VLM output.
Handles:
  - Fenced Markdown code blocks (```json ... ```)
  - Balanced curly brace depth tracking
  - Trailing comma syntax errors (, } and , ])
  - Truncated generations (auto-closing strings, arrays, and dictionaries)
  - Perception schema normalization and regex fallback extraction for visual_state fields
Also reads setup B's one-word move answers (parse_move_choice).
"""

import json
import re
from typing import Any, Dict, Iterable, Optional, Tuple


_VISUAL_KEY_ALIASES = {
    "arm_relation_to_object": ["arm_relation_to_cube", "arm_relation"],
    "object_grasped": ["cube_grasped", "grasped"],
}


def ensure_perception_keys(d: Dict[str, Any], raw_text: str = "") -> Dict[str, Any]:
    """
    Normalizes a VLM perception output to {"reasoning": {...}, "visual_state": {...}}.
    Accepts legacy cube-specific key names. If no JSON could be parsed, recovers the
    visual_state enum fields from the raw text by regex. Never invents an action decision.
    """
    if not isinstance(d, dict):
        d = {}

    vs = d.get("visual_state")
    if not isinstance(vs, dict):
        vs = {}

    for canonical, aliases in _VISUAL_KEY_ALIASES.items():
        if canonical not in vs:
            for alias in aliases:
                if alias in vs:
                    vs[canonical] = vs.pop(alias)
                    break

    if raw_text:
        if "gripper_status" not in vs:
            m = re.search(r'"gripper_status"\s*:\s*"(OPEN|CLAMPED|CLOSED)"', raw_text)
            if m:
                vs["gripper_status"] = m.group(1)
        if "arm_relation_to_object" not in vs:
            m = re.search(r'"arm_relation_to_(?:object|cube)"\s*:\s*"([A-Z_]+)"', raw_text)
            if m:
                vs["arm_relation_to_object"] = m.group(1)
        if "object_grasped" not in vs:
            m = re.search(r'"(?:object|cube)_grasped"\s*:\s*(true|false)', raw_text, re.IGNORECASE)
            if m:
                vs["object_grasped"] = m.group(1).lower() == "true"

    d["visual_state"] = vs
    if not isinstance(d.get("reasoning"), dict):
        d["reasoning"] = {"raw": (raw_text[:200] if raw_text else "No observations provided.")}
    return d


def extract_json(raw_text: str, perception: bool = True) -> Dict[str, Any]:
    """
    Robustly extracts and parses JSON from model generation text.
    Uses multi-stage recovery:
      1. Direct parse
      2. Trailing comma cleanup
      3. Open quote and brace closure for truncated streams
      4. Regex field extraction as ultimate fallback (perception mode only)

    perception=True normalizes the result to the perception schema (reasoning + visual_state).
    perception=False returns the parsed object unchanged ({} if nothing parses), e.g. for task plans.
    """
    def _finish(data: Dict[str, Any]) -> Dict[str, Any]:
        return ensure_perception_keys(data, raw_text) if perception else data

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
            return _finish(data)
    except Exception:
        pass

    # 2. Clean trailing commas: , \s* } -> } and , \s* ] -> ]
    sub = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        data = json.loads(sub)
        if isinstance(data, dict):
            return _finish(data)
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
            return _finish(data)
    except Exception:
        pass

    # 4. Fallback: Regex extraction of critical fields
    if not perception:
        print("[Planner Warning] JSON parse failed on task-plan output.")
        return {}
    print("[Planner Warning] JSON parse failed on raw output; extracting fields via regex...")
    return ensure_perception_keys({}, raw_text)


# Characters a model may wrap around a one-word answer: quotes, backticks, Markdown bold, a final period
_ANSWER_WRAPPING = "`'\"*.:;,!()[]{} \n\t"


def parse_move_choice(text: str, options: Iterable[str]) -> Tuple[Optional[str], str]:
    """
    Setup B: the VLM's answer to the move question -> (option key or None, how it was read).

      exact      the whole answer is one option name, ignoring case and wrapping such as quotes or a period
      contained  a longer answer that names exactly one option, written in capitals as in the list
      ambiguous  a longer answer that names more than one option
      none       no option name at all, or an empty answer

    Only exact and contained answers become moves; the caller counts anything else as no move. Inside a
    longer answer only capitalized names count, so the word "open" in a sentence is not read as OPEN.
    """
    keys = list(options)
    cleaned = (text or "").strip().strip(_ANSWER_WRAPPING).upper()
    if not cleaned:
        return None, "none"
    if cleaned in keys:
        return cleaned, "exact"
    found = {k for k in keys if re.search(rf"(?<![A-Za-z_]){re.escape(k)}(?![A-Za-z_])", text)}
    if len(found) == 1:
        return found.pop(), "contained"
    return None, "ambiguous" if found else "none"
