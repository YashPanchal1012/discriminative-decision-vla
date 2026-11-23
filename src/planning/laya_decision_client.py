"""
Laya Decision Client for SO-101 Robotic VLA System.
Interfaces with Convai Innovations' Laya (ModernBERT System 1 decision engine)
to provide ultra-low latency, calibrated discriminative decision-making
over discrete action primitives.
"""
import time
from typing import Dict, Any, Optional
import torch

try:
    from laya import Router
except ImportError:
    Router = None


DEFAULT_PRIMITIVE_CRITERIA = {
    "APPROACH_PRE_GRASP": "Arm is retracted or high (EEF Z > 1.0m); needs to move directly above the cube.",
    "DESCEND_TO_OBJECT": "Gripper is hovering above the cube (EEF Z ~ 0.95m-1.00m) with open jaws aligned; needs to descend vertically.",
    "GRASP_OBJECT": "Gripper is lowered to table level (EEF Z ~ 0.83m) flanking the cube; needs to close jaws to grasp.",
    "LIFT_OBJECT": "Gripper is clamped firmly on the cube at table level (Z ~ 0.83m); needs to elevate vertically.",
    "HOLD_STABLE": "Gripper is elevated high holding the cube aloft in mid-air (EEF Z > 0.95m); task completed.",
    "RECOVERY_REOPEN": "Grasp missed; jaws closed empty on the table or in air while cube remains on table; needs to reopen.",
}


class LayaDecisionClient:
    """Client for Laya ModernBERT System 1 Decision Model."""

    def __init__(self, device: Optional[str] = None, model_name: str = "english"):
        if Router is None:
            raise ImportError("laya package is not installed. Run `pip install laya`.")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        print(f"[LayaDecisionClient] Initializing Laya Router on {self.device} (model: {self.model_name})...")

        # Explicitly configure router with target model to prevent unexpected downloads
        self.router = Router(
            models={self.model_name: ("convaiinnovations/laya", None if self.model_name == "english" else self.model_name)},
            default=self.model_name,
            device=self.device,
        )
        self.router.preload([self.model_name])
        print(f"[LayaDecisionClient] Laya '{self.model_name}' checkpoint ready on {self.device}.")

    def is_healthy(self) -> bool:
        """Check if the Laya decision engine is loaded and responsive."""
        return self.router is not None

    def build_state_record(
        self,
        visual_state: Dict[str, Any],
        reasoning: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        current_stage: Optional[str] = None,
        vlm_proposed_intent: Optional[str] = None,
    ) -> str:
        """
        Formats VLM visual perception outputs, reasoning, and robot proprioceptive
        telemetry into an enriched text record for the decision engine.
        """
        lines = ["=== ROBOT & SCENE PERCEPTION RECORD ==="]

        # 1. Telemetry if available
        if telemetry:
            eef_z = telemetry.get("eef_z")
            if eef_z is not None:
                lines.append(f"- Measured EEF Elevation: Z = {eef_z:.3f} m (table surface ~ 0.80 m)")
            grip_q = telemetry.get("gripper_qpos")
            if grip_q is not None:
                ap_str = "OPEN (aperture ~ 0.60)" if grip_q > 0.4 else ("CLAMPED ON CUBE (aperture ~ 0.20)" if grip_q > 0.1 else "CLOSED EMPTY (aperture <= 0.05)")
                lines.append(f"- Measured Gripper Aperture: {grip_q:.3f} -> State: {ap_str}")

        # 2. Visual state from VLM
        if visual_state:
            lines.append(f"- Gripper Visual State: {visual_state.get('gripper_status', 'UNKNOWN')}")
            lines.append(f"- Arm Spatial Relation: {visual_state.get('arm_relation_to_cube', 'UNKNOWN')}")
            grasped = visual_state.get('cube_grasped', False)
            lines.append(f"- Cube Grasped Status: {'YES (Cube is held in jaws)' if grasped else 'NO (Cube rests on table surface)'}")

        # 3. Overall Stages
        if current_stage:
            lines.append(f"- Manipulation Stage: {current_stage}")
        if vlm_proposed_intent:
            lines.append(f"- VLM Proposed Sub-goal: {vlm_proposed_intent}")

        # 4. Spatial reasoning from VLM (dynamically unpack all keys)
        if reasoning and isinstance(reasoning, dict):
            lines.append("- Physical Scene & Spatial Reasoning:")
            for k, v in reasoning.items():
                clean_k = k.replace("_", " ").title()
                lines.append(f"  * {clean_k}: {v}")

        return "\n".join(lines)

    def decide_action_primitive(
        self,
        visual_state: Dict[str, Any],
        reasoning: Optional[Dict[str, Any]] = None,
        telemetry: Optional[Dict[str, Any]] = None,
        current_stage: Optional[str] = None,
        vlm_proposed_intent: Optional[str] = None,
        criteria: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Queries Laya to evaluate the VLM perception record
        and return calibrated probabilities across robotic action primitives.
        """
        state_record = self.build_state_record(
            visual_state=visual_state,
            reasoning=reasoning,
            telemetry=telemetry,
            current_stage=current_stage,
            vlm_proposed_intent=vlm_proposed_intent,
        )
        active_criteria = criteria or DEFAULT_PRIMITIVE_CRITERIA

        questions = {
            "action_primitive": {
                "type": "choice",
                "instructions": (
                    "Evaluate the physical scene, camera elevation, aperture, and whether the cube is held "
                    "to decide the single correct next robotic action primitive to execute."
                ),
                "criteria": active_criteria,
            }
        }

        t0 = time.perf_counter()
        try:
            raw_res = self.router.predict(state_record, questions)
            latency_ms = (time.perf_counter() - t0) * 1000

            # Extract answer details
            answers = raw_res.get("answers", {})
            action_ans = answers.get("action_primitive", {})
            chosen_primitive = action_ans.get("choice", "UNKNOWN")
            probabilities = action_ans.get("probabilities", {})
            confidence = action_ans.get("answer_confidence", action_ans.get("confidence", 0.0))
            sorted_probs = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))

            return {
                "success": True,
                "backend": "laya",
                "choice": chosen_primitive,
                "decision_primitive": chosen_primitive,
                "confidence": confidence,
                "probabilities": sorted_probs,
                "raw_response": raw_res,
                "latency_ms": latency_ms,
                "model": f"laya-{self.model_name}",
                "device": self.device,
                "state_record": state_record,
            }
        except Exception as e:
            return {
                "success": False,
                "backend": "laya",
                "error": str(e),
                "latency_ms": (time.perf_counter() - t0) * 1000,
                "state_record": state_record,
            }


if __name__ == "__main__":
    client = LayaDecisionClient()
    test_state = {
        "gripper_status": "OPEN",
        "arm_relation_to_cube": "HOVERING_ABOVE_CUBE",
        "cube_grasped": False,
    }
    test_reasoning = {
        "side_view_elevation": "Gripper is hovering 15cm directly above the cube with jaws open.",
        "top_view_alignment": "Gripper is horizontally centered over the cube.",
    }
    test_telemetry = {"eef_z": 0.982, "gripper_qpos": 0.58}

    print("\n--- Running Laya Decision Test ---")
    decision = client.decide_action_primitive(test_state, test_reasoning, test_telemetry)
    print(f"Decision: {decision['decision_primitive']} (Confidence: {decision['confidence']:.4f})")
    print(f"Latency: {decision['latency_ms']:.2f} ms")
    print("Probabilities:")
    for prim, p in decision["probabilities"].items():
        print(f"  {prim:22s}: {p:.4f}")
