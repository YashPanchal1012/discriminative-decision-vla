"""
H2O-Lightning Decision Client for SO-101 Robotic VLA System.
Interfaces with llama-server's native /v1/systemone endpoint to provide
calibrated discriminative decision-making over discrete action primitives.
"""
import time
import json
from typing import Dict, Any, Optional
import requests


DEFAULT_PRIMITIVE_CRITERIA = {
    "APPROACH_PRE_GRASP": "Arm is retracted or high (EEF Z > 1.0m); needs to move directly above the cube.",
    "DESCEND_TO_OBJECT": "Gripper is hovering above the cube (EEF Z ~ 0.95m-1.00m) with open jaws aligned; needs to descend vertically.",
    "GRASP_OBJECT": "Gripper is lowered to table level (EEF Z ~ 0.83m) flanking the cube; needs to close jaws to grasp.",
    "LIFT_OBJECT": "Gripper is clamped firmly on the cube at table level (Z ~ 0.83m); needs to elevate vertically.",
    "HOLD_STABLE": "Gripper is elevated high holding the cube aloft in mid-air (EEF Z > 0.95m); task completed.",
    "RECOVERY_REOPEN": "Grasp missed; jaws closed empty on the table or in air while cube remains on table; needs to reopen.",
}


class H2ODecisionClient:
    """Client for H2O-Lightning System One Decision API."""

    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/v1/systemone"
        self.timeout = timeout

    def is_healthy(self) -> bool:
        """Check if the H2O decision server is responsive."""
        try:
            # Simple probe using a minimal test state
            payload = {
                "state": "System status check.",
                "questions": {
                    "health": {
                        "type": "choice",
                        "instructions": "Is the system healthy?",
                        "criteria": {"YES": "System is online.", "NO": "System is offline."}
                    }
                }
            }
            res = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            return res.status_code == 200
        except Exception:
            return False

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
        telemetry into an enriched text record for the H2O decision engine.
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
        Queries H2O-Lightning to evaluate the VLM perception record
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

        payload = {
            "state": state_record,
            "questions": {
                "action_primitive": {
                    "type": "choice",
                    "instructions": "Based on the perception record, what is the single optimal action primitive for the robot arm to execute?",
                    "criteria": active_criteria,
                }
            }
        }

        t0 = time.time()
        try:
            resp = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            latency_ms = (time.time() - t0) * 1000.0

            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                    "latency_ms": latency_ms,
                    "state_record": state_record,
                }

            data = resp.json()
            answer_data = data.get("answers", {}).get("action_primitive", {})
            choice = answer_data.get("choice", "UNKNOWN")
            confidence = answer_data.get("confidence", 0.0)
            probabilities = answer_data.get("probabilities", {})

            # Sort probabilities descending
            sorted_probs = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))

            return {
                "success": True,
                "choice": choice,
                "confidence": confidence,
                "probabilities": sorted_probs,
                "latency_ms": latency_ms,
                "model": data.get("model", "H2O-Lightning-4B"),
                "state_record": state_record,
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "latency_ms": (time.time() - t0) * 1000.0,
                "state_record": state_record,
            }


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("Testing H2ODecisionClient against http://localhost:8080/v1/systemone")
    print("=" * 65)

    client = H2ODecisionClient()
    if not client.is_healthy():
        print("[Error] H2O server is NOT responding on http://localhost:8080.")
        print("Please start it with: llama-server.exe -hf h2oai/h2o-lightning-4b-gguf:Q4_K_M --port 8080")
        exit(1)

    print("[Connected] H2O Decision Server is online!")

    # Test Scenario: Gripper clamped on cube at table level
    mock_visual_state = {
        "gripper_status": "CLAMPED",
        "arm_relation_to_cube": "AT_CUBE_LEVEL",
        "cube_grasped": True,
    }
    mock_reasoning = {
        "side_view_elevation": "Gripper is at Z=0.835m, in contact with table surface.",
        "top_view_alignment": "Gripper jaws surround the red cube securely.",
        "gripper_analysis": "Jaws are clamped with aperture ~0.20.",
        "cube_status_analysis": "Cube is firmly grasped and ready for elevation.",
    }
    mock_telemetry = {"eef_z": 0.835, "gripper_qpos": 0.20}

    print("\n[Querying Decision Engine] Sending Mock VLM State to H2O...")
    decision = client.decide_action_primitive(mock_visual_state, mock_reasoning, mock_telemetry)

    if not decision.get("success"):
        print(f"[Error] Decision query failed: {decision.get('error')}")
        exit(1)

    print(f"\nExecution Latency: {decision['latency_ms']:.1f} ms")
    print(f"Decision Winner:   >>> {decision['choice']} <<< (Confidence: {decision['confidence']:.2%})")
    print("\nFull Calibrated Probability Distribution:")
    for prim, prob in decision["probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"  {prim:<20} {prob:>6.2%} | {bar}")
    print("=" * 65 + "\n")
