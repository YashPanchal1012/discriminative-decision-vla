"""
Laya Binned Action Client (Method A - RT-2 Style Action Binning).
Uses Convai Innovations' Laya (ModernBERT System 1) to predict multi-head
discretized Cartesian action deltas [dx, dy, dz] and gripper commands
in a single parallel forward pass (<100ms).
"""
import time
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch

try:
    from laya import Router
except ImportError:
    Router = None


# Discrete Action Bins and Criteria Definitions for ModernBERT
BINNED_ACTION_QUESTIONS = {
    "delta_x": {
        "type": "choice",
        "instructions": "Select the forward/backward (X-axis) displacement needed to align the gripper with the target.",
        "criteria": {
            "reach_forward_large": "Target is significantly ahead (+X); move forward by +3cm to +5cm.",
            "reach_forward_small": "Target is slightly ahead (+X); fine-tune forward by +1cm to +2cm.",
            "hold_x": "End-effector is aligned on X-axis (planar error < 1cm); maintain current X position.",
            "retract_small": "Target is slightly behind (-X); fine-tune backward by -1cm to -2cm.",
            "retract_large": "Target is significantly behind (-X); move backward by -3cm to -5cm.",
        },
    },
    "delta_y": {
        "type": "choice",
        "instructions": "Select the lateral left/right (Y-axis) displacement needed to center the gripper over the target.",
        "criteria": {
            "shift_left_large": "Target is to the left (+Y); translate left by +3cm to +5cm.",
            "shift_left_small": "Target is slightly to the left (+Y); fine-tune left by +1cm to +2cm.",
            "hold_y": "End-effector is centered on Y-axis (error < 1cm); maintain current Y position.",
            "shift_right_small": "Target is slightly to the right (-Y); fine-tune right by -1cm to -2cm.",
            "shift_right_large": "Target is to the right (-Y); translate right by -3cm to -5cm.",
        },
    },
    "delta_z": {
        "type": "choice",
        "instructions": "Select the vertical elevation (Z-axis) action based on table clearance and task phase.",
        "criteria": {
            "descend_fast": "Arm is hovering high aloft (Z > 0.94m) over target; descend rapidly (-4cm to -6cm).",
            "descend_fine": "Arm is near table/cube level (Z ~ 0.88m-0.92m); descend gently to table grasp height (-1cm to -2cm).",
            "hold_z": "Maintain current vertical elevation; arm is in planar transit or actively clamping.",
            "lift_up": "Object is clamped in jaws; elevate vertically upward (+5cm to +8cm) into the air.",
        },
    },
    "gripper_action": {
        "type": "choice",
        "instructions": "Select the gripper jaw command based on object contact and phase.",
        "criteria": {
            "open_jaws": "Keep or open jaws wide to approach, descend, or release the object.",
            "clamp_object": "Close jaws firmly to clamp the object at grasp elevation.",
            "maintain_grip": "Keep jaws firmly clamped holding the object aloft in mid-air.",
        },
    },
}

# De-quantization mapping: Discrete Bins -> Continuous Metric Values (meters / gripper command)
DELTA_MAP = {
    "delta_x": {
        "reach_forward_large": +0.035,
        "reach_forward_small": +0.015,
        "hold_x": 0.0,
        "retract_small": -0.015,
        "retract_large": -0.035,
    },
    "delta_y": {
        "shift_left_large": +0.035,
        "shift_left_small": +0.015,
        "hold_y": 0.0,
        "shift_right_small": -0.015,
        "shift_right_large": -0.035,
    },
    "delta_z": {
        "descend_fast": -0.045,
        "descend_fine": -0.015,
        "hold_z": 0.0,
        "lift_up": +0.045,
    },
    "gripper_action": {
        "open_jaws": +1.0,
        "clamp_object": -1.0,
        "maintain_grip": -1.0,
    },
}


class LayaBinnedActionClient:
    """Client that queries Laya ModernBERT to predict multi-dimensional action bins."""

    def __init__(self, device: Optional[str] = None, model_name: str = "english"):
        if Router is None:
            raise ImportError("laya package is not installed. Run `pip install laya`.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        print(f"[LayaBinnedActionClient] Initializing Laya Router on {self.device} (model: {self.model_name})...")

        self.router = Router(
            models={self.model_name: ("convaiinnovations/laya", None if self.model_name == "english" else self.model_name)},
            default=self.model_name,
            device=self.device,
        )
        self.router.preload([self.model_name])
        print(f"[LayaBinnedActionClient] Laya '{self.model_name}' ready on {self.device}.")

    def build_perception_record(
        self,
        eef_pos: np.ndarray,
        target_pos: Optional[np.ndarray],
        gripper_qpos: float,
        instruction: str = "Pick up the object",
        is_grasped: bool = False,
    ) -> str:
        """Constructs an explicit spatial state record for the ModernBERT router."""
        lines = ["=== ROBOT & WORKSPACE TELEMETRY ==="]
        lines.append(f"- Instruction: {instruction}")
        lines.append(f"- Current EEF Position: X = {eef_pos[0]:.3f} m, Y = {eef_pos[1]:.3f} m, Z = {eef_pos[2]:.3f} m")

        if target_pos is not None:
            dx = target_pos[0] - eef_pos[0]
            dy = target_pos[1] - eef_pos[1]
            dz = target_pos[2] - eef_pos[2] if len(target_pos) > 2 else 0.840 - eef_pos[2]
            err_xy = np.sqrt(dx**2 + dy**2)

            lines.append(f"- Target Position: X = {target_pos[0]:.3f} m, Y = {target_pos[1]:.3f} m")
            lines.append(f"- Relative Displacement Vector (Target - EEF):")
            lines.append(f"  * X delta: {dx*1000:+.1f} mm ({'TARGET IS FORWARD (+X)' if dx > 0.015 else ('TARGET IS BEHIND (-X)' if dx < -0.015 else 'ALIGNED ON X')})")
            lines.append(f"  * Y delta: {dy*1000:+.1f} mm ({'TARGET IS LEFT (+Y)' if dy > 0.015 else ('TARGET IS RIGHT (-Y)' if dy < -0.015 else 'ALIGNED ON Y')})")
            lines.append(f"  * Planar Error: {err_xy*1000:.1f} mm ({'ALIGNED OVER TARGET' if err_xy < 0.015 else 'NOT ALIGNED'})")

        # Elevation phase
        if eef_pos[2] > 0.940:
            elev_phase = "HIGH ALOFT / HOVER LEVEL (Z > 0.94m)"
        elif eef_pos[2] > 0.885:
            elev_phase = "MID DESCENT LEVEL (Z ~ 0.89m-0.94m)"
        else:
            elev_phase = "TABLE GRASP LEVEL (Z ~ 0.875m)"
        lines.append(f"- Vertical Elevation Status: {elev_phase}")

        # Gripper phase
        if is_grasped or (gripper_qpos < 0.8 and gripper_qpos > 0.1):
            grip_str = f"CLAMPED ON OBJECT (joint = {gripper_qpos:.3f} rad, firm contact)"
        elif gripper_qpos <= 0.05:
            grip_str = f"CLOSED EMPTY (joint = {gripper_qpos:.3f} rad)"
        else:
            grip_str = f"OPEN WIDE (joint = {gripper_qpos:.3f} rad, aperture ~ 80mm)"
        lines.append(f"- Gripper Actuator Status: {grip_str}")
        lines.append(f"- Object Held in Jaws: {'YES' if is_grasped else 'NO'}")

        return "\n".join(lines)

    def predict_action_deltas(
        self,
        eef_pos: np.ndarray,
        target_pos: Optional[np.ndarray],
        gripper_qpos: float,
        instruction: str = "Pick up the object",
        is_grasped: bool = False,
    ) -> Dict[str, Any]:
        """
        Runs Laya multi-question predict and de-quantizes choices into metric action commands.
        Returns:
            dict containing raw_choices, confidences, cartesian_delta ([dx, dy, dz]),
            gripper_cmd, mean_confidence, and latency_ms.
        """
        state_record = self.build_perception_record(
            eef_pos=eef_pos,
            target_pos=target_pos,
            gripper_qpos=gripper_qpos,
            instruction=instruction,
            is_grasped=is_grasped,
        )

        t0 = time.perf_counter()
        raw_res = self.router.predict(state_record, BINNED_ACTION_QUESTIONS)
        latency_ms = (time.perf_counter() - t0) * 1000

        answers = raw_res.get("answers", {})

        # Extract discrete choices and confidences
        raw_choices = {}
        confidences = {}
        for q_name in ["delta_x", "delta_y", "delta_z", "gripper_action"]:
            ans = answers.get(q_name, {})
            raw_choices[q_name] = ans.get("choice")
            confidences[q_name] = ans.get("answer_confidence", ans.get("confidence", 0.0))

        # De-quantize into metric Cartesian delta
        dx = DELTA_MAP["delta_x"].get(raw_choices.get("delta_x"), 0.0)
        dy = DELTA_MAP["delta_y"].get(raw_choices.get("delta_y"), 0.0)
        dz = DELTA_MAP["delta_z"].get(raw_choices.get("delta_z"), 0.0)
        grip_cmd = DELTA_MAP["gripper_action"].get(raw_choices.get("gripper_action"), +1.0)

        mean_conf = float(np.mean(list(confidences.values()))) if confidences else 0.0

        return {
            "success": True,
            "raw_choices": raw_choices,
            "confidences": confidences,
            "mean_confidence": mean_conf,
            "cartesian_delta": np.array([dx, dy, dz], dtype=float),
            "gripper_cmd": float(grip_cmd),
            "latency_ms": latency_ms,
            "state_record": state_record,
        }
