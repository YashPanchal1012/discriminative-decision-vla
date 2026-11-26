"""
Laya Decision Client for SO-101 Robotic VLA System.
Interfaces with Convai Innovations' Laya (ModernBERT System 1 decision engine)
to provide low-latency, calibrated discriminative decisions.

The choice options are supplied per call (generated from the current task plan by
task_plan.build_decision_options), so the same model serves any task.
"""
import time
from typing import Dict, Any, Optional
import torch

try:
    from laya import Router
except ImportError:
    Router = None

from .state_record import build_state_record

QUESTION_ID = "action_primitive"
QUESTION_INSTRUCTIONS = (
    "Using the measured gripper height, gripper servo state, planar errors to the target points, "
    "and the camera observations, choose the option whose description matches the current "
    "state of the robot and scene."
)


def build_questions(criteria: Dict[str, str]) -> Dict[str, Any]:
    """Laya question block for one decision. Shared with the eval set (evaluation/label_decisions.py)."""
    return {QUESTION_ID: {"type": "choice", "instructions": QUESTION_INSTRUCTIONS, "criteria": criteria}}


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
        # Recorded in experiment logs (src/evaluation) to tell checkpoints apart
        self.model_id = "convaiinnovations/laya" + ("" if model_name == "english" else f"/{model_name}")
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

    def decide_action_primitive(
        self,
        visual_state: Dict[str, Any],
        reasoning: Optional[Dict[str, Any]],
        telemetry: Optional[Dict[str, Any]],
        criteria: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Queries Laya with the VLM perception + robot telemetry record and returns calibrated
        probabilities over `criteria` (option key -> description of the state in which that
        option is the right next action).
        """
        state_record = build_state_record(visual_state=visual_state, reasoning=reasoning, telemetry=telemetry)
        questions = build_questions(criteria)

        t0 = time.perf_counter()
        try:
            raw_res = self.router.predict(state_record, questions)
            latency_ms = (time.perf_counter() - t0) * 1000

            # Extract answer details
            answers = raw_res.get("answers", {})
            action_ans = answers.get(QUESTION_ID, {})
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
    # Run from src/:  python -m planning.laya_decision_client
    from .task_plan import Skill, expand_plan, build_decision_options

    positions = {"red_cube": (-0.24, 0.05), "blue_cube": (-0.25, -0.06)}
    plan = expand_plan(
        "Put the red cube to the right of the blue cube",
        [Skill("PICK", "red_cube"), Skill("PLACE", "red_cube", "blue_cube", "right_of")],
        positions,
    )
    pointer = 1  # APPROACH done; DESCEND expected
    criteria, _ = build_decision_options(plan, pointer)

    test_state = {
        "focus_object": "red cube",
        "gripper_status": "OPEN",
        "arm_relation_to_object": "HOVERING_ABOVE_OBJECT",
        "object_grasped": False,
        "object_on_table": True,
    }
    test_reasoning = {
        "side_view_observation": "Gripper is hovering well above the red cube with jaws open.",
        "top_view_observation": "Gripper is horizontally centered over the red cube.",
    }
    test_telemetry = {"eef_z": 0.960, "gripper_qpos": 1.50, "planar_errors": {"the red cube": 6.0}}

    client = LayaDecisionClient()
    print(build_state_record(test_state, test_reasoning, test_telemetry))
    decision = client.decide_action_primitive(test_state, test_reasoning, test_telemetry, criteria)
    print(f"Decision: {decision.get('choice')} (Confidence: {decision.get('confidence', 0):.4f})")
    print(f"Latency: {decision.get('latency_ms', 0):.2f} ms")
    for opt, p in decision.get("probabilities", {}).items():
        print(f"  {opt:24s}: {p:.4f}")
