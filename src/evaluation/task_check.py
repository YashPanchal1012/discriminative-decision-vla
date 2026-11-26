"""
src/evaluation/task_check.py

Checks from simulator truth whether an episode really did what the instruction asked. The live loop
calls an episode a success when its DONE step runs, and DONE checks nothing for a PLACE task, so a
can knocked over at the right spot counted as placed (log.md Challenge 56).

The task comes from the instruction text when it parses (random instructions always do), otherwise
from the VLM plan. So a plan that misread the instruction fails here even if it was carried out.

  PICK(obj)                 obj touches both jaws and sits at least LIFT_DZ_M above its resting height
  PLACE(obj, ref, relation) obj is released, rests within TIP_DZ_M of its resting height (a can lying
                            on its side is 21 mm low, one leaning on a cube 6.5 mm), and lies on the
                            requested side of ref: at least MIN_ALONG_M along the relation direction,
                            within 45 degrees of it, and no farther than both half extents + MAX_GAP_M.
                            "near" only needs the distance limit.

Used ONLY for scoring (summarize.py); never by the VLM, Laya, the guard or the controller.
"""
import re
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from planning.task_plan import OBJECT_CATALOG, RELATIONS, RELATION_PHRASES
    from evaluation.oracle import LIFT_DZ_M
except ImportError:
    from src.planning.task_plan import OBJECT_CATALOG, RELATIONS, RELATION_PHRASES
    from src.evaluation.oracle import LIFT_DZ_M

TIP_DZ_M = 0.004       # resting height change that means tipped over, stacked or propped up
MIN_ALONG_M = 0.020    # object centre at least this far past the reference along the relation
MAX_GAP_M = 0.080      # centre distance beyond both half extents that no longer counts as "next to"


def parse_instruction(text: str) -> Optional[Dict[str, Any]]:
    """{"skill": "PICK", "object"} or {"skill": "PLACE", "object", "reference", "relation"}; None if unclear."""
    t = " ".join(str(text or "").lower().split())
    found = sorted((m.start(), name) for name, spec in OBJECT_CATALOG.items()
                   for m in re.finditer(re.escape(spec["display"]), t))
    objects = [name for _, name in found]
    relation = None
    for rel, phrase in sorted(RELATION_PHRASES.items(), key=lambda kv: -len(kv[1])):
        if re.search(r"\b" + re.escape(phrase) + r"\b", t):
            relation = rel
            break
    if relation and len(objects) == 2 and objects[0] != objects[1]:
        return {"skill": "PLACE", "object": objects[0], "reference": objects[1], "relation": relation}
    if relation is None and len(set(objects)) == 1:
        return {"skill": "PICK", "object": objects[0]}
    return None


def task_from_plan(plan_record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Final skill of a logged plan (results "plan" event, field "plan")."""
    skills = (plan_record or {}).get("skills") or []
    if not skills:
        return None
    last = skills[-1]
    if last.get("name") == "PLACE":
        return {"skill": "PLACE", "object": last.get("obj"), "reference": last.get("reference"),
                "relation": last.get("relation")}
    return {"skill": "PICK", "object": last.get("obj")}


def check_task(task: Dict[str, Any], final: Dict[str, Any], rest: Dict[str, List[float]]) -> Dict[str, Any]:
    """
    task:  parse_instruction() / task_from_plan() output
    final: sim ground truth at the end of the episode (evaluation/sim_truth.py)
    rest:  true object positions when the episode was planned (grounding event "ground_truth")
    Returns {"ok": bool, "reason": str, ...measurements}.
    """
    obj = task["object"]
    objects = final.get("objects") or {}
    if obj not in objects or obj not in rest:
        return {"ok": False, "reason": f"{obj} not in the ground truth"}
    pos = np.asarray(objects[obj], dtype=float)
    dz = float(pos[2] - rest[obj][2])
    held = obj in (final.get("held") or [])
    out: Dict[str, Any] = {"dz_mm": round(dz * 1000, 1), "held": held}

    if task["skill"] == "PICK":
        if not held:
            return {**out, "ok": False, "reason": f"{obj} is not in the gripper"}
        if dz < LIFT_DZ_M:
            return {**out, "ok": False, "reason": f"{obj} only {dz * 1000:.0f} mm above the table"}
        return {**out, "ok": True, "reason": f"{obj} held {dz * 1000:.0f} mm up"}

    ref, relation = task["reference"], task["relation"]
    if ref not in objects:
        return {**out, "ok": False, "reason": f"{ref} not in the ground truth"}
    if held:
        return {**out, "ok": False, "reason": f"{obj} still in the gripper"}
    if abs(dz) > TIP_DZ_M:
        how = "tipped over or fell" if dz < 0 else "resting on something"
        return {**out, "ok": False, "reason": f"{obj} {how} ({dz * 1000:+.1f} mm from its resting height)"}

    d = pos[:2] - np.asarray(objects[ref][:2], dtype=float)
    dist = float(np.linalg.norm(d))
    max_dist = OBJECT_CATALOG[obj]["half_extent"] + OBJECT_CATALOG[ref]["half_extent"] + MAX_GAP_M
    out.update(dist_mm=round(dist * 1000, 1))
    if dist > max_dist:
        return {**out, "ok": False, "reason": f"{obj} {dist * 1000:.0f} mm from the {ref} (max {max_dist * 1000:.0f})"}
    direction = RELATIONS.get(relation)
    if direction is not None:
        u = np.asarray(direction, dtype=float)
        along = float(d @ u)
        lateral = abs(float(d[0] * u[1] - d[1] * u[0]))
        out.update(along_mm=round(along * 1000, 1), lateral_mm=round(lateral * 1000, 1))
        if along < MIN_ALONG_M or lateral > along:
            return {**out, "ok": False,
                    "reason": f"{obj} not {RELATION_PHRASES[relation]} the {ref} "
                              f"(along {along * 1000:.0f} mm, sideways {lateral * 1000:.0f} mm)"}
    return {**out, "ok": True, "reason": f"{obj} {RELATION_PHRASES[relation]} the {ref}"}


def check_episode(instruction: str, plan_record: Optional[Dict[str, Any]], final: Optional[Dict[str, Any]],
                  rest: Optional[Dict[str, List[float]]]) -> Dict[str, Any]:
    """check_task() with the task taken from the instruction, else the plan; never raises."""
    task = parse_instruction(instruction) or task_from_plan(plan_record)
    if task is None:
        return {"ok": None, "reason": "could not tell the task from the instruction or the plan"}
    if not final or not rest:
        return {"ok": None, "reason": "no ground truth logged", "task": task}
    return {**check_task(task, final, rest), "task": task}
