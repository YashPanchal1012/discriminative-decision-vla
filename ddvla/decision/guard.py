"""
Step mode: who decides, and the telemetry check before anything runs.

  choose()       Laya's option when it answers above the confidence threshold, else a conservative rule:
                 RECOVER on a visible failure, otherwise follow the plan pointer.
  verify_step()  checks the chosen step against measured telemetry (gripper height, jaw angle and load,
                 planar error) and moves it back, forward or to RECOVER when its precondition does not
                 hold. This stops stage skipping and perception loops (log.md Challenges 27, 37, 51).
"""
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..catalog import OBJECT_CATALOG
from ..config import CONFIG
from ..planning.plan import TaskPlan, sibling_step
from .step_options import Action


def is_clamped(gripper_qpos: float, gripper_load: Optional[float] = None) -> bool:
    """
    Holding check. Prefer servo load when available: the thin pen lets the jaws close to within about
    5 mrad of the empty-closed angle. Without load, fall back to the angle band.
    """
    if gripper_load is not None:
        return abs(gripper_load) >= CONFIG.GRIPPER_HOLD_LOAD_MIN and gripper_qpos < CONFIG.GRIPPER_OPEN_THRESHOLD
    return CONFIG.GRIPPER_CLAMP_MIN < gripper_qpos < CONFIG.GRIPPER_CLAMP_MAX


def is_open(gripper_qpos: float) -> bool:
    return gripper_qpos >= CONFIG.GRIPPER_OPEN_THRESHOLD


# ------------------------------------------------------------------------------
# Decision: Laya first, rule fallback
# ------------------------------------------------------------------------------

def rule_fallback(visual_state: Optional[Dict[str, Any]], pointer: int) -> Action:
    """Used when Laya cannot decide: RECOVER on a visible failure, otherwise follow the plan pointer."""
    vs = visual_state or {}
    gripper = str(vs.get("gripper_status", "")).upper()
    relation = str(vs.get("arm_relation_to_object", "")).upper()
    grasped = bool(vs.get("object_grasped", False))
    if relation == "MISSED_OBJECT" or (gripper == "CLOSED" and not grasped):
        return ("recover", -1)
    return ("step", pointer)


def decision_source(laya_result: Optional[Dict[str, Any]], actions: Dict[str, Action]) -> str:
    """Who decides this cycle: 'laya', 'fallback_low_conf' or 'fallback_unavailable'."""
    if isinstance(laya_result, dict) and laya_result.get("success") and laya_result.get("choice") in actions:
        if laya_result.get("confidence", 0.0) >= CONFIG.SYS1_CONFIDENCE_THRESHOLD:
            return "laya"
        return "fallback_low_conf"
    return "fallback_unavailable"


def choose(visual_state: Optional[Dict[str, Any]], laya_result: Optional[Dict[str, Any]],
           actions: Dict[str, Action], pointer: int) -> Action:
    source = decision_source(laya_result, actions)
    if source == "laya":
        choice, conf = laya_result["choice"], laya_result.get("confidence", 0.0)
        print(f"  [Decision] Laya confident ({conf:.1%}) -> >>> {choice} <<<")
        return actions[choice]
    fallback = rule_fallback(visual_state, pointer)
    if source == "fallback_low_conf":
        print(f"  [Decision] Laya low confidence ({laya_result.get('confidence', 0.0):.1%} for "
              f"{laya_result['choice']}) -> rule fallback {fallback}")
    else:
        print(f"  [Decision] Laya unavailable -> rule fallback {fallback}")
    return fallback


# ------------------------------------------------------------------------------
# Telemetry check of the chosen step
# ------------------------------------------------------------------------------

def verify_step(plan: TaskPlan, action: Action, eef_pos: np.ndarray, gripper_qpos: float,
                object_xy: Dict[str, Tuple[float, float]], gripper_load: Optional[float] = None) -> Action:
    """
    Applies the telemetry preconditions to the chosen action. May move the step back (precondition not met),
    forward (already satisfied, which breaks perception loops) or to RECOVER.
    """
    if action[0] != "step":
        return action
    idx = action[1]
    st = plan.steps[idx]
    z = float(eef_pos[2])
    clamped = is_clamped(gripper_qpos, gripper_load)
    opened = is_open(gripper_qpos)

    def err_to(xy) -> float:
        return float(np.linalg.norm(np.asarray(eef_pos[:2]) - np.asarray(xy))) if xy is not None else 999.0

    def go(kind: str, why: str) -> Action:
        j = sibling_step(plan, idx, kind)
        if j is None:
            return ("step", idx)
        print(f"  [Progression Guard] {why} -> >>> {plan.steps[j].key} <<<")
        return ("step", j)

    def recover(why: str) -> Action:
        print(f"  [Progression Guard] {why} -> >>> RECOVER <<<")
        return ("recover", -1)

    def advance(why: str) -> Action:
        if idx + 1 < len(plan.steps):
            print(f"  [Progression Guard] {why} -> advancing to >>> {plan.steps[idx + 1].key} <<<")
            return ("step", idx + 1)
        return ("step", idx)

    obj_err = err_to(object_xy.get(st.obj))
    place_err = err_to(st.place_xy)
    grasp_z = OBJECT_CATALOG[st.obj]["grasp_z"]
    hover_z = CONFIG.ELEVATION_HOVER
    align = CONFIG.ALIGN_TOLERANCE_M

    if st.kind == "APPROACH":
        if obj_err < align and abs(z - hover_z) < CONFIG.HOVER_ELEVATION_TOLERANCE_M and opened:
            return advance(f"already hovering above the {st.obj} ({obj_err * 1000:.1f} mm)")
    elif st.kind == "DESCEND":
        if obj_err >= align or not opened:
            return go("APPROACH", f"not aligned above the {st.obj} with open jaws (err {obj_err * 1000:.1f} mm)")
        if z <= grasp_z + 0.065:
            return advance(f"already at grasp height Z={z:.3f} m")
    elif st.kind == "GRASP":
        if not opened:
            return go("APPROACH", "jaws are not open before grasping")
        if obj_err >= align:
            return go("APPROACH", f"not aligned with the {st.obj} (err {obj_err * 1000:.1f} mm)")
        if z > grasp_z + 0.065:
            return go("DESCEND", f"too high to grasp (Z={z:.3f} m)")
    elif st.kind == "LIFT":
        if opened:
            return go("GRASP", "jaws still open")
        if not clamped:
            return recover(f"jaws closed empty (servo {gripper_qpos:.3f})")
    elif st.kind in ("TRANSPORT", "LOWER", "RELEASE"):
        if not clamped:
            return recover(f"object no longer clamped (servo {gripper_qpos:.3f})")
        if st.kind == "TRANSPORT" and z < CONFIG.ELEVATION_LIFT_MIN:
            return go("LIFT", f"object not lifted yet (Z={z:.3f} m)")
        if st.kind == "LOWER" and place_err >= align:
            return go("TRANSPORT", f"not above the placement point (err {place_err * 1000:.1f} mm)")
        if st.kind == "RELEASE" and z > grasp_z + CONFIG.PLACE_RELEASE_CLEARANCE_M + 0.03:
            return go("LOWER", f"object not lowered to the table yet (Z={z:.3f} m)")
    elif st.kind == "DONE" and st.final_skill == "PICK":
        if not clamped:
            return recover("task marked done but nothing is clamped")
        if z < CONFIG.ELEVATION_LIFT_MIN:
            return go("LIFT", f"object not lifted (Z={z:.3f} m)")
    return action
