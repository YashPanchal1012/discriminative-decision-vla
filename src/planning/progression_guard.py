"""
src/planning/progression_guard.py

Physical verification, confidence arbitration, and state progression logic for VLA execution.
Guarantees that:
  1. System 1 (ModernBERT) and System 2 (VLM) subgoals are arbitrated via calibrated confidence.
  2. Physical preconditions (distance, elevation, true clamp force) prevent stage skipping.
  3. Visual reporting banners clearly display the reasoning breakdown and probability distributions.
"""

from typing import Optional, Any, Tuple, List, Dict
import numpy as np


class ProgressionGuard:
    """
    Guards execution against perceptual loops and false completion by verifying
    physical proprioceptive telemetry before advancing manipulation primitives.
    """

    CONFIDENCE_THRESHOLD: float = 0.45
    CLAMP_LOWER_BOUND: float = -0.173
    CLAMP_UPPER_BOUND: float = 0.800
    ALIGN_TOLERANCE_M: float = 0.035
    LIFT_THRESHOLD_Z: float = 0.915

    @classmethod
    def is_clamped(cls, gripper_qpos: float) -> bool:
        """True physical grasp check: jaws clamped on an object (not fully open ~1.745 and not fully closed empty <= -0.174)."""
        return cls.CLAMP_LOWER_BOUND < gripper_qpos < cls.CLAMP_UPPER_BOUND

    @classmethod
    def arbitrate(cls, vlm_intent: Optional[str], decision_res: Optional[Any]) -> str:
        """
        Arbitrates between deliberate System 2 VLM intent and fast System 1 ModernBERT decision.
        System 1 overrides VLM only when its calibrated confidence meets or exceeds the threshold.
        """
        sys1_choice = None
        sys1_conf = 0.0

        if isinstance(decision_res, dict):
            sys1_choice = decision_res.get("choice")
            sys1_conf = decision_res.get("confidence", 0.0)
        elif isinstance(decision_res, list) and len(decision_res) > 0 and decision_res[0]:
            sys1_choice = decision_res[0].get("choice")
            sys1_conf = decision_res[0].get("confidence", 0.0)

        if sys1_choice and sys1_conf >= cls.CONFIDENCE_THRESHOLD:
            print(f"  [Arbitration] System 1 Confident ({sys1_conf:.1%}) -> Selecting >>> {sys1_choice} <<<")
            return sys1_choice
        elif vlm_intent:
            if sys1_choice:
                print(f"  [Arbitration] System 1 Low Confidence ({sys1_conf:.1%}) -> Following VLM Intent: >>> {vlm_intent} <<<")
            else:
                print(f"  [Arbitration] Following VLM Intent: >>> {vlm_intent} <<<")
            return vlm_intent
        else:
            return sys1_choice or "APPROACH_PRE_GRASP"

    @classmethod
    def verify_and_advance(
        cls,
        candidate_primitive: str,
        eef_pos: np.ndarray,
        gripper_qpos: float,
        target_xy: Optional[Tuple[float, float]],
        hover_elevation: float = 0.960,
        grasp_elevation: float = 0.875,
    ) -> Tuple[str, bool, bool]:
        """
        Applies physical telemetry sanity checks to candidate primitive:
          - Prevents descending/grasping/lifting when arm is unaligned.
          - Advances primitives forward when physical prerequisites are satisfied.
        
        Returns:
          (verified_primitive, is_clamped, is_task_complete)
        """
        planar_err_m = (
            float(np.linalg.norm(eef_pos[:2] - np.array(target_xy)))
            if target_xy is not None
            else 999.0
        )
        clamped = cls.is_clamped(gripper_qpos)
        verified = candidate_primitive

        # 1. Stage Sanity Check: Arm must be planar aligned and near hover elevation before descent/grasp/lift
        if planar_err_m >= cls.ALIGN_TOLERANCE_M or eef_pos[2] > (hover_elevation + 0.050):
            if verified in ["DESCEND_TO_OBJECT", "GRASP_OBJECT", "LIFT_OBJECT", "HOLD_STABLE"]:
                print(
                    f"  [Progression Guard] Arm is unaligned (planar err={planar_err_m*1000:.1f}mm, Z={eef_pos[2]:.3f}m). "
                    f"Forcing >>> APPROACH_PRE_GRASP <<<"
                )
                verified = "APPROACH_PRE_GRASP"

        # 2. Stage Progression Advancement
        if (
            verified == "APPROACH_PRE_GRASP"
            and planar_err_m < 0.025
            and abs(eef_pos[2] - hover_elevation) < 0.040
            and gripper_qpos > 0.8
        ):
            print(
                f"  [Progression Guard] Arm is already hovering above target ({planar_err_m*1000:.1f}mm error). "
                f"Advancing >>> DESCEND_TO_OBJECT <<<"
            )
            verified = "DESCEND_TO_OBJECT"

        elif (
            verified == "DESCEND_TO_OBJECT"
            and eef_pos[2] <= (grasp_elevation + 0.065)
            and gripper_qpos > 0.8
        ):
            print(
                f"  [Progression Guard] Arm is lowered at grasp elevation Z={eef_pos[2]:.3f}m. "
                f"Advancing >>> GRASP_OBJECT <<<"
            )
            verified = "GRASP_OBJECT"

        elif verified == "GRASP_OBJECT" and clamped:
            print(
                f"  [Progression Guard] Object clamped in jaws (servo={gripper_qpos:.3f}). "
                f"Advancing >>> LIFT_OBJECT <<<"
            )
            verified = "LIFT_OBJECT"

        elif verified == "LIFT_OBJECT" and eef_pos[2] >= cls.LIFT_THRESHOLD_Z and clamped:
            print(
                f"  [Progression Guard] Object elevated to Z={eef_pos[2]:.3f}m. "
                f"Advancing >>> HOLD_STABLE <<<"
            )
            verified = "HOLD_STABLE"

        is_complete = (verified == "HOLD_STABLE" and clamped and eef_pos[2] >= cls.LIFT_THRESHOLD_Z)
        return verified, clamped, is_complete


def print_plan_banner(plan: Dict[str, Any], decision_res: Optional[Any], elapsed: float, query_id: int):
    """Prints a structured banner detailing physical reasoning and calibrated System 1 probabilities."""
    print("\n" + "=" * 70)
    print(f"  VLM HIGH-LEVEL SEMANTIC PLAN #{query_id} (Latency: {elapsed:.2f}s)")
    print("=" * 70)
    reasoning = plan.get("reasoning", {})
    if isinstance(reasoning, dict):
        print("  [Step-by-Step Physical Analysis]:")
        for k, v in reasoning.items():
            clean_k = k.replace("_", " ").title()
            print(f"    - {clean_k}: {v}")
    else:
        print(f"  Reasoning: {reasoning}")

    visual_state = plan.get("visual_state", {})
    print(f"  Visual State:         {visual_state}")
    print(f"  Detected Stage:       {plan.get('current_stage')}")
    print(f"  VLM Proposed Intent:  >>> {plan.get('next_subgoal_intent')} <<<")
    print(f"  Task Complete:        {plan.get('is_task_complete')}")

    if decision_res:
        decisions_to_show = []
        if isinstance(decision_res, dict) and decision_res.get("success"):
            decisions_to_show.append(decision_res)
        elif isinstance(decision_res, list):
            decisions_to_show.extend([d for d in decision_res if d and d.get("success")])

        for dec in decisions_to_show:
            backend_label = (
                "Laya (ModernBERT System 1)"
                if dec.get("backend") == "laya"
                else "H2O-Lightning Discriminative Decision Layer"
            )
            print(f"\n  [{backend_label}]")
            print(f"  Decision Latency: {dec.get('latency_ms', 0):.1f} ms")
            print(f"  Winner Primitive: >>> {dec.get('choice')} <<< (Confidence: {dec.get('confidence', 0):.2%})")
            print("  Calibrated Action Primitive Probabilities:")
            probs = dec.get("probabilities", {})
            for prim, p in probs.items():
                bar = "█" * int(p * 25)
                marker = " ◄── WINNER" if prim == dec.get("choice") else ""
                print(f"    {prim:<20} {p:>6.2%} | {bar}{marker}")
    print("=" * 70 + "\n")
