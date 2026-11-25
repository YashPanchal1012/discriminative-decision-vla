"""
src/planning/progression_guard.py

Decision selection and physical verification for plan-driven VLA execution:
  1. choose(): Laya (System 1) picks among the plan-generated options (redo previous step,
     current step, next step, RECOVER, REPLAN). If Laya is unavailable, fails, or is below the
     confidence threshold, a conservative rule over the VLM visual_state decides instead.
  2. verify_step(): physical telemetry preconditions for the chosen step prevent stage skipping
     and loops (e.g. no DESCEND unless aligned above the object; no TRANSPORT unless clamped).
  3. print_plan_banner(): shows VLM perception and Laya's probability distribution.

Actions are tuples: ("step", index) | ("recover", -1) | ("replan", -1).
"""

from typing import Optional, Any, Tuple, Dict
import numpy as np

try:
    from config import CONFIG
except ImportError:
    from src.config import CONFIG

try:
    from .task_plan import TaskPlan, OBJECT_CATALOG
except ImportError:
    from task_plan import TaskPlan, OBJECT_CATALOG

Action = Tuple[str, int]


class ProgressionGuard:
    """Chooses the next action and checks it against proprioceptive telemetry before execution."""

    CONFIDENCE_THRESHOLD: float = CONFIG.SYS1_CONFIDENCE_THRESHOLD
    CLAMP_LOWER_BOUND: float = CONFIG.GRIPPER_CLAMP_MIN
    CLAMP_UPPER_BOUND: float = CONFIG.GRIPPER_CLAMP_MAX
    ALIGN_TOLERANCE_M: float = CONFIG.ALIGN_TOLERANCE_M
    LIFT_THRESHOLD_Z: float = CONFIG.ELEVATION_LIFT_MIN

    @classmethod
    def is_clamped(cls, gripper_qpos: float, gripper_load: Optional[float] = None) -> bool:
        """
        Holding check. Prefer servo load when available (thin objects like the pen let the jaws close to
        within ~5 mrad of the empty-closed angle); fall back to the angle band otherwise.
        """
        if gripper_load is not None:
            return abs(gripper_load) >= CONFIG.GRIPPER_HOLD_LOAD_MIN and gripper_qpos < CONFIG.GRIPPER_OPEN_THRESHOLD
        return cls.CLAMP_LOWER_BOUND < gripper_qpos < cls.CLAMP_UPPER_BOUND

    @staticmethod
    def is_open(gripper_qpos: float) -> bool:
        return gripper_qpos >= CONFIG.GRIPPER_OPEN_THRESHOLD

    # --------------------------------------------------------------------------
    # 1. Decision: Laya first, conservative rule fallback
    # --------------------------------------------------------------------------

    @staticmethod
    def rule_fallback(visual_state: Optional[Dict[str, Any]], pointer: int) -> Action:
        """Used when Laya can't decide: recover on visible failure, otherwise follow the plan pointer."""
        vs = visual_state or {}
        gripper = str(vs.get("gripper_status", "")).upper()
        relation = str(vs.get("arm_relation_to_object", "")).upper()
        grasped = bool(vs.get("object_grasped", False))
        if relation == "MISSED_OBJECT" or (gripper == "CLOSED" and not grasped):
            return ("recover", -1)
        return ("step", pointer)

    @classmethod
    def decision_source(cls, decision_res: Optional[Dict[str, Any]], actions: Dict[str, Action]) -> str:
        """Who decides this cycle: 'laya', 'fallback_low_conf' or 'fallback_unavailable'."""
        if isinstance(decision_res, dict) and decision_res.get("success") and decision_res.get("choice") in actions:
            if decision_res.get("confidence", 0.0) >= cls.CONFIDENCE_THRESHOLD:
                return "laya"
            return "fallback_low_conf"
        return "fallback_unavailable"

    @classmethod
    def choose(
        cls,
        visual_state: Optional[Dict[str, Any]],
        decision_res: Optional[Dict[str, Any]],
        actions: Dict[str, Action],
        pointer: int,
    ) -> Action:
        source = cls.decision_source(decision_res, actions)
        if source == "laya":
            choice, conf = decision_res["choice"], decision_res.get("confidence", 0.0)
            print(f"  [Decision] Laya confident ({conf:.1%}) -> >>> {choice} <<<")
            return actions[choice]
        fallback = cls.rule_fallback(visual_state, pointer)
        if source == "fallback_low_conf":
            print(f"  [Decision] Laya low confidence ({decision_res.get('confidence', 0.0):.1%} for "
                  f"{decision_res['choice']}) -> rule fallback {fallback}")
        else:
            print(f"  [Decision] Laya unavailable -> rule fallback {fallback}")
        return fallback

    # --------------------------------------------------------------------------
    # 2. Physical verification of the chosen step
    # --------------------------------------------------------------------------

    @staticmethod
    def _sibling(plan: TaskPlan, idx: int, kind: str) -> Optional[int]:
        """Index of the nearest step of `kind` at or before idx for the same object."""
        obj = plan.steps[idx].obj
        for j in range(idx, -1, -1):
            if plan.steps[j].kind == kind and plan.steps[j].obj == obj:
                return j
        return None

    @classmethod
    def verify_step(
        cls,
        plan: TaskPlan,
        action: Action,
        eef_pos: np.ndarray,
        gripper_qpos: float,
        object_xy: Dict[str, Tuple[float, float]],
        gripper_load: Optional[float] = None,
    ) -> Action:
        """
        Applies telemetry preconditions to the chosen action. May move the step back (unmet
        precondition), forward (already satisfied: prevents perceptual loops), or to RECOVER.
        """
        if action[0] != "step":
            return action
        idx = action[1]
        st = plan.steps[idx]
        z = float(eef_pos[2])
        clamped = cls.is_clamped(gripper_qpos, gripper_load)
        opened = cls.is_open(gripper_qpos)

        def err_to(xy) -> float:
            return float(np.linalg.norm(np.asarray(eef_pos[:2]) - np.asarray(xy))) if xy is not None else 999.0

        def go(kind: str, why: str) -> Action:
            j = cls._sibling(plan, idx, kind)
            if j is None:
                return ("step", idx)
            print(f"  [Progression Guard] {why} -> >>> {plan.steps[j].key} <<<")
            return ("step", j)

        def recover(why: str) -> Action:
            print(f"  [Progression Guard] {why} -> >>> RECOVER <<<")
            return ("recover", -1)

        obj_err = err_to(object_xy.get(st.obj))
        place_err = err_to(st.place_xy)
        grasp_z = OBJECT_CATALOG[st.obj]["grasp_z"]
        hover_z = CONFIG.ELEVATION_HOVER

        if st.kind == "APPROACH":
            if obj_err < cls.ALIGN_TOLERANCE_M and abs(z - hover_z) < CONFIG.HOVER_ELEVATION_TOLERANCE_M and opened:
                return cls._advance(plan, idx, f"already hovering above the {st.obj} ({obj_err * 1000:.1f} mm)")
        elif st.kind == "DESCEND":
            if obj_err >= cls.ALIGN_TOLERANCE_M or not opened:
                return go("APPROACH", f"not aligned above the {st.obj} with open jaws (err {obj_err * 1000:.1f} mm)")
            if z <= grasp_z + 0.065:
                return cls._advance(plan, idx, f"already at grasp height Z={z:.3f} m")
        elif st.kind == "GRASP":
            if not opened:
                return go("APPROACH", "jaws are not open before grasping")
            if obj_err >= cls.ALIGN_TOLERANCE_M:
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
            if st.kind == "TRANSPORT" and z < cls.LIFT_THRESHOLD_Z:
                return go("LIFT", f"object not lifted yet (Z={z:.3f} m)")
            if st.kind == "LOWER" and place_err >= cls.ALIGN_TOLERANCE_M:
                return go("TRANSPORT", f"not above the placement point (err {place_err * 1000:.1f} mm)")
            if st.kind == "RELEASE" and z > grasp_z + CONFIG.PLACE_RELEASE_CLEARANCE_M + 0.03:
                return go("LOWER", f"object not lowered to the table yet (Z={z:.3f} m)")
        elif st.kind == "DONE" and st.final_skill == "PICK":
            if not clamped:
                return recover("task marked done but nothing is clamped")
            if z < cls.LIFT_THRESHOLD_Z:
                return go("LIFT", f"object not lifted (Z={z:.3f} m)")
        return action

    @staticmethod
    def _advance(plan: TaskPlan, idx: int, why: str) -> Action:
        if idx + 1 < len(plan.steps):
            print(f"  [Progression Guard] {why} -> advancing to >>> {plan.steps[idx + 1].key} <<<")
            return ("step", idx + 1)
        return ("step", idx)


def print_plan_banner(plan: Dict[str, Any], decision_res: Optional[Any], elapsed: float, query_id: int):
    """Prints the VLM perception and Laya's calibrated probabilities for one query."""
    print("\n" + "=" * 70)
    print(f"  QUERY #{query_id}: VLM PERCEPTION -> LAYA DECISION (Latency: {elapsed:.2f}s)")
    print("=" * 70)
    reasoning = plan.get("reasoning", {})
    if isinstance(reasoning, dict):
        print("  [VLM Camera Observations]:")
        for k, v in reasoning.items():
            print(f"    - {k.replace('_', ' ').title()}: {v}")
    else:
        print(f"  Observations: {reasoning}")

    print("  [VLM Visual State]:")
    for k, v in (plan.get("visual_state") or {}).items():
        print(f"    - {k}: {v}")

    if isinstance(decision_res, dict) and not decision_res.get("success"):
        print(f"\n  [Laya (ModernBERT System 1)] Decision failed: {decision_res.get('error')}")
    elif isinstance(decision_res, dict):
        dec = decision_res
        print("\n  [Laya (ModernBERT System 1)]")
        print(f"  Decision Latency: {dec.get('latency_ms', 0):.1f} ms")
        print(f"  Winner Primitive: >>> {dec.get('choice')} <<< (Confidence: {dec.get('confidence', 0):.2%})")
        print("  Calibrated Action Primitive Probabilities:")
        for prim, p in dec.get("probabilities", {}).items():
            bar = "█" * int(p * 25)
            marker = " ◄── WINNER" if prim == dec.get("choice") else ""
            print(f"    {prim:<20} {p:>6.2%} | {bar}{marker}")
    print("=" * 70 + "\n")
