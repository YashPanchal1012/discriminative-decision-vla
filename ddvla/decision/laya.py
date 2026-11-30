"""
System 1: Laya, Convai Innovations' ModernBERT decision model (`pip install laya`).

One call: a text state record plus a set of labelled options -> the chosen option with calibrated
probabilities, in about a tenth to a half of a second on the laptop GPU. The options come with every call,
so the same model works for any task.

PyTorch and laya are imported only when a LayaClient is created, so the rest of the package runs without them.
"""
import time
from typing import Any, Dict, Optional

from .state_record import build_state_record
from .step_options import build_questions

PUBLISHED_MODEL = "convaiinnovations/laya"


class LayaClient:
    def __init__(self, device: Optional[str] = None, checkpoint: Optional[str] = None):
        """
        checkpoint  None for the published zero-shot "english" model, or a local directory written by
                    laya.train.finetune (a fine-tuned model)
        """
        try:
            import torch
            import laya
        except ImportError as e:
            raise ImportError("Laya needs PyTorch and `pip install laya` (see README).") from e

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = checkpoint
        # Recorded in run.json so results from different checkpoints are kept apart
        self.model_id = checkpoint or PUBLISHED_MODEL
        print(f"[Laya] Loading {self.model_id} on {self.device}...")
        if checkpoint:
            self.model = laya.load(checkpoint, device=self.device)
        else:
            # Name the model explicitly so the Router never downloads another checkpoint
            self.model = laya.Router(models={"english": (PUBLISHED_MODEL, None)}, default="english",
                                     device=self.device)
            self.model.preload(["english"])
        print("[Laya] Ready.")

    def choose(self, state_record: str, questions: Dict[str, Any]) -> Dict[str, Any]:
        """One Laya call: a state text and one choice question -> the choice, its confidence, all probabilities."""
        (qid, _), = questions.items()
        t0 = time.perf_counter()
        try:
            raw = self.model.predict(state_record, questions)
            latency_ms = (time.perf_counter() - t0) * 1000
            answer = raw.get("answers", {}).get(qid, {})
            probabilities = answer.get("probabilities", {})
            return {
                "success": True,
                "choice": answer.get("choice", "UNKNOWN"),
                "confidence": answer.get("answer_confidence", answer.get("confidence", 0.0)),
                "probabilities": dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)),
                "latency_ms": latency_ms,
                "model": self.model_id,
                "device": self.device,
            }
        except Exception as e:
            return {"success": False, "error": str(e), "latency_ms": (time.perf_counter() - t0) * 1000,
                    "model": self.model_id}

    def decide(self, visual_state: Dict[str, Any], reasoning: Optional[Dict[str, Any]],
               telemetry: Optional[Dict[str, Any]], criteria: Dict[str, str]) -> Dict[str, Any]:
        """
        Step mode: probabilities over `criteria` (option key -> description of the state in which that option
        is the right next action), given the VLM perception and robot telemetry.
        """
        state_record = build_state_record(visual_state=visual_state, reasoning=reasoning, telemetry=telemetry)
        result = self.choose(state_record, build_questions(criteria))
        result["state_record"] = state_record
        return result


if __name__ == "__main__":
    # Smoke test: python -m ddvla.decision.laya
    from ..planning.plan import Skill, expand_plan
    from .step_options import build_step_options

    plan = expand_plan("Put the red cube to the right of the blue cube",
                       [Skill("PICK", "red_cube"), Skill("PLACE", "red_cube", "blue_cube", "right_of")],
                       {"red_cube": (-0.24, 0.05), "blue_cube": (-0.25, -0.06)})
    criteria, _ = build_step_options(plan, pointer=1)   # APPROACH done; DESCEND expected
    state = {"focus_object": "red cube", "gripper_status": "OPEN", "arm_relation_to_object": "HOVERING_ABOVE_OBJECT",
             "object_grasped": False, "object_on_table": True}
    telemetry = {"eef_z": 0.960, "gripper_qpos": 1.50, "planar_errors": {"the red cube": 6.0}}
    result = LayaClient().decide(state, {}, telemetry, criteria)
    print(result["state_record"])
    print(f"Choice: {result.get('choice')} ({result.get('confidence', 0):.2f}), {result['latency_ms']:.0f} ms")
    for option, p in result.get("probabilities", {}).items():
        print(f"  {option:24s} {p:.3f}")
