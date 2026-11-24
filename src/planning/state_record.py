"""
src/planning/state_record.py

Builds the text record that the System 1 decision engine (Laya ModernBERT) reads.

Division of labour:
  - System 2 (VLM) contributes PERCEPTION ONLY: what it sees in the two camera views.
  - Proprioceptive telemetry (EEF height, gripper servo angle, planar errors to target points)
    comes straight from the robot.
  - The record deliberately contains NO action suggestion from the VLM, so the
    primitive decision is made by System 1 alone.
"""

from typing import Dict, Any, Optional

try:
    from config import CONFIG
except ImportError:
    from src.config import CONFIG


TABLE_Z = 0.80  # Table surface elevation in world frame (m)

# Laya choice criteria are generated per task from the plan: see task_plan.build_decision_options().


def describe_gripper(gripper_qpos: float, gripper_load: Optional[float] = None) -> str:
    """Maps servo angle (and load, when available) to a physical state using the shared config thresholds."""
    if gripper_qpos >= CONFIG.GRIPPER_OPEN_THRESHOLD:
        return "OPEN"
    if gripper_load is not None:
        if abs(gripper_load) >= CONFIG.GRIPPER_HOLD_LOAD_MIN:
            return "CLAMPED ON OBJECT (jaws stalled against an object)"
        return "CLOSED EMPTY (jaws fully shut, nothing between them)"
    if CONFIG.GRIPPER_CLAMP_MIN < gripper_qpos < CONFIG.GRIPPER_CLAMP_MAX:
        return "CLAMPED ON OBJECT (jaws stalled against an object)"
    return "CLOSED EMPTY (jaws fully shut, nothing between them)"


def build_state_record(
    visual_state: Dict[str, Any],
    reasoning: Optional[Dict[str, Any]] = None,
    telemetry: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Formats VLM perception and robot telemetry into the text record for System 1.

    telemetry keys (all optional):
      eef_z, gripper_qpos, gripper_load (servo effort, N*m),
      planar_errors: {"<target description>": error_mm, ...}  e.g. {"the red cube": 4.2,
                     "the spot to the left of the blue cube": 88.0}
    """
    lines = ["=== ROBOT & SCENE PERCEPTION RECORD ==="]

    # 1. Proprioceptive telemetry
    if telemetry:
        eef_z = telemetry.get("eef_z")
        if eef_z is not None:
            lines.append(
                f"- Measured EEF Elevation: Z = {eef_z:.3f} m "
                f"({(eef_z - TABLE_Z) * 100:.1f} cm above the table surface at {TABLE_Z:.2f} m)"
            )
        grip_q = telemetry.get("gripper_qpos")
        if grip_q is not None:
            lines.append(
                f"- Measured Gripper Servo Angle: {grip_q:.3f} rad -> {describe_gripper(grip_q, telemetry.get('gripper_load'))}"
            )
        tol_mm = CONFIG.ALIGN_TOLERANCE_M * 1000
        for desc, err_mm in (telemetry.get("planar_errors") or {}).items():
            aligned = err_mm < tol_mm
            lines.append(
                f"- Measured Planar Error from Gripper to {desc}: {err_mm:.1f} mm "
                f"({'ALIGNED above it' if aligned else 'NOT above it'})"
            )

    # 2. Visual perception from the VLM (about the step's active object)
    if visual_state:
        obj = visual_state.get("focus_object", "object")
        lines.append(f"- Gripper Visual State: {visual_state.get('gripper_status', 'UNKNOWN')}")
        lines.append(f"- Arm Relation to the {obj}: {visual_state.get('arm_relation_to_object', 'UNKNOWN')}")
        grasped = visual_state.get("object_grasped", False)
        lines.append(
            f"- {obj.capitalize()} Grasped (visual): "
            f"{'YES (held in the jaws)' if grasped else 'NO (not in the jaws)'}"
        )
        if "object_on_table" in visual_state:
            on_table = visual_state.get("object_on_table")
            lines.append(f"- {obj.capitalize()} Resting on Table (visual): {'YES' if on_table else 'NO (lifted)'}")

    # 3. Free-text observations from the VLM
    if reasoning and isinstance(reasoning, dict):
        lines.append("- Camera Observations:")
        for k, v in reasoning.items():
            lines.append(f"  * {k.replace('_', ' ').title()}: {v}")

    return "\n".join(lines)
