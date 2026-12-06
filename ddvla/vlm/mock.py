"""
Offline stand-in for the VLM, for testing the loop without a GPU or a Colab session.

  plan_task()  reads the plan straight from the instruction text (planning.plan.parse_instruction)
  perceive()     always reports "nothing unusual": jaws open, arm away, object on the table. The rule fallback
                 then follows the plan, and the telemetry guard corrects it, so episodes still run end to end.
  choose_move()  setup B: answers with the hint it is handed, the rule's move, so an offline setup B run makes
                 the same moves as setup D and tests the loop, not the model.
  ground()       returns nothing, so object positions come from HSV grounding (cubes only).

Results from mock runs say nothing about VLM quality; tag them so they stay out of comparisons.
"""
from typing import Any, Dict, List, Optional

from ..planning.plan import parse_instruction


class MockVLM:
    model_id = "mock"

    def health(self) -> Dict[str, Any]:
        return {"status": "ready", "model_id": self.model_id}

    def plan_task(self, img_side, img_top, instruction: str, available_objects: List[str]) -> Dict[str, Any]:
        task = parse_instruction(instruction)
        if task is None or task["object"] not in available_objects:
            return {"feasible": False, "reason": "the mock planner could not parse this instruction", "steps": []}
        steps = [{"skill": "PICK", "object": task["object"]}]
        if task["skill"] == "PLACE":
            steps.append({"skill": "PLACE", "object": task["object"], "reference": task["reference"],
                          "relation": task["relation"]})
        return {"reasoning": "mock plan from the instruction text", "feasible": True, "steps": steps}

    def perceive(self, img_side, img_top, focus_object: str, reference_object: Optional[str] = None) -> Dict[str, Any]:
        return {
            "reasoning": {"mock": "fixed neutral perception"},
            "visual_state": {"gripper_status": "OPEN", "arm_relation_to_object": "AWAY_FROM_OBJECT",
                             "object_grasped": False, "object_on_table": True, "focus_object": focus_object},
        }

    def choose_move(self, img_side, img_top, prompt: str, hint: Optional[str] = None) -> Dict[str, Any]:
        return {"ok": True, "text": hint or "", "latency_s": 0.0, "server_ms": 0.0}

    def ground(self, image: Any, description: str) -> Optional[Dict[str, Any]]:
        return None
