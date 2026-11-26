"""
src/planning/vlm_planner_engine.py

System 2 (VLM) for the SO-101 robot arm. Two roles:

  1. plan_task(): once per task (and on replanning), turn the instruction + camera views into a
     short list of parameterized skills, e.g. [PICK(red_cube), PLACE(red_cube, blue_cube, near)].
  2. perceive():  every decision cycle, describe the scene with respect to the current step's
     object (gripper state, arm-object relation, whether the object is held). It does NOT choose
     the next step; Laya (System 1) does that from this perception plus telemetry.

Backends:
  - 'colab':  Qwen VLM on Google Colab (colab/vlm_server.py, POST /generate)
  - 'gemini': Google Gemini API

All prompts live here; the Colab server is a generic images+prompt -> text endpoint.
"""

import os
import sys
from typing import Optional, Dict, Any, List
from PIL import Image

# Ensure planning directory is in import search path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    from .json_parser import extract_json, ensure_perception_keys
    from .task_plan import build_task_planning_prompt
except ImportError:
    from json_parser import extract_json, ensure_perception_keys
    from task_plan import build_task_planning_prompt

IMAGE_LABELS = [
    "Camera View 1 (Side Profile - vertical elevation and lift status):",
    "Camera View 2 (Top Overhead Birdview - horizontal centering and jaw placement):",
]


PERCEPTION_SYSTEM_PROMPT = """You are the visual perception module of an SO-101 robotic arm doing tabletop manipulation.
Your ONLY job is to describe the current scene accurately. Do NOT decide or suggest the robot's next action.

You are given TWO synchronized camera views:
- Camera View 1 (Side Profile): shows the gripper's height above the table and whether an object is lifted.
- Camera View 2 (Top Overhead Birdview): shows whether the gripper is horizontally centered over objects and where the jaws sit.

Describe the scene with respect to the FOCUS OBJECT named below.

Field definitions:
- gripper_status:
    "OPEN"    = jaws visibly apart.
    "CLAMPED" = jaws closed onto an object, which is between them.
    "CLOSED"  = jaws shut with nothing between them.
- arm_relation_to_object (relative to the focus object):
    "AWAY_FROM_OBJECT"      = gripper is parked, retracted, or not above the focus object.
    "HOVERING_ABOVE_OBJECT" = gripper is centered above the focus object, clearly higher than it.
    "AT_OBJECT_LEVEL"       = gripper is lowered to the focus object's height, jaws on either side of it.
    "LIFTED_WITH_OBJECT"    = gripper is raised and the focus object is held off the table.
    "MISSED_OBJECT"         = gripper is near the focus object but it is not between the jaws.
- object_grasped: true only if the focus object is held between the jaws.
- object_on_table: true if the focus object is resting on the table surface.

Respond with valid JSON only, observations FIRST:
{
  "reasoning": {
    "side_view_observation": "<gripper height and focus-object lift status from Camera View 1>",
    "top_view_observation": "<horizontal centering and jaw placement relative to the focus object and any reference object from Camera View 2>",
    "gripper_observation": "<what the jaws look like and whether the focus object is between them>"
  },
  "visual_state": {
    "gripper_status": "OPEN" | "CLAMPED" | "CLOSED",
    "arm_relation_to_object": "AWAY_FROM_OBJECT" | "HOVERING_ABOVE_OBJECT" | "AT_OBJECT_LEVEL" | "LIFTED_WITH_OBJECT" | "MISSED_OBJECT",
    "object_grasped": true | false,
    "object_on_table": true | false
  }
}
"""


class VLMPlannerEngine:
    """Queries a VLM (Colab-hosted Qwen or Gemini) for task plans and scene perception."""

    def __init__(
        self,
        backend: str = "colab",
        api_key: Optional[str] = None,
        vlm_model: str = "gemini-3.5-flash-lite",
        colab_url: Optional[str] = None,
    ):
        self.backend = backend
        self.api_key = api_key
        self.vlm_model = vlm_model
        self.colab_url = colab_url or os.environ.get("COLAB_VLM_URL")
        self._colab_client = None
        self.model_id = vlm_model if backend == "gemini" else None  # Colab: reported by the server's /health
        self._init_backend()

    def _init_backend(self):
        if self.backend == "gemini":
            self.api_key = (
                self.api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            if not self.api_key:
                raise ValueError(
                    "\n[Planner Init Error] No Gemini API key found! Set GEMINI_API_KEY in .env "
                    "or pass --api_key."
                )
            print(f"[Planner Init] Connected to Google Gemini API (model: {self.vlm_model}).")
        elif self.backend == "colab":
            if not self.colab_url:
                raise ValueError(
                    "\n[Planner Init Error] No Colab VLM URL provided! Pass --colab_url or set COLAB_VLM_URL."
                )
            try:
                from colab_vlm_client import ColabVLMClient
            except ImportError:
                from planning.colab_vlm_client import ColabVLMClient
            self._colab_client = ColabVLMClient(endpoint_url=self.colab_url)
            health = self._colab_client.check_health()
            self.model_id = health.get("model_id") or "unknown"
            print(
                f"[Planner Init] Colab VLM server at {self.colab_url} -> "
                f"status={health.get('status')}, model={health.get('model_id', 'unknown')}"
            )
        else:
            raise ValueError(f"Unknown VLM backend '{self.backend}' (expected 'colab' or 'gemini').")

    # --------------------------------------------------------------------------
    # Backend-agnostic generation
    # --------------------------------------------------------------------------

    def _generate(self, img_side: Image.Image, img_top: Image.Image, prompt: str, max_new_tokens: int = 768) -> str:
        """Sends [side, top] images + prompt to the backend and returns raw text ('' on failure)."""
        if self.backend == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.vlm_model,
                contents=[IMAGE_LABELS[0], img_side, IMAGE_LABELS[1], img_top, prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
            return getattr(response, "text", None) or ""

        if self.backend == "colab":
            res = self._colab_client.generate(
                [img_side, img_top], prompt, image_labels=IMAGE_LABELS, max_new_tokens=max_new_tokens
            )
            return (res or {}).get("text", "") or ""

        return ""

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    def plan_task(
        self,
        img_side: Image.Image,
        img_top: Image.Image,
        instruction: str,
        available_objects: List[str],
    ) -> Dict[str, Any]:
        """
        Asks the VLM to decompose the instruction into skills.
        Returns the raw parsed JSON ({"reasoning", "feasible", "reason", "steps"}) or {} on failure.
        Validation happens in task_plan.parse_skills().
        """
        prompt = build_task_planning_prompt(instruction, available_objects)
        raw = self._generate(img_side, img_top, prompt, max_new_tokens=512)
        if not raw:
            return {}
        data = extract_json(raw, perception=False)
        data.setdefault("_raw", raw[:400])
        return data

    def perceive(
        self,
        img_side: Image.Image,
        img_top: Image.Image,
        instruction: str,
        focus_object: str,
        reference_object: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        One perception pass with respect to `focus_object` (display name, e.g. "red cube").
        Returns {"reasoning": {...}, "visual_state": {..., "focus_object": ...}} or {} on failure.

        `instruction` is kept for the call signature but left out of the prompt: with "Lift the blue cube" in
        context, Qwen reported CLAMPED / LIFTED_WITH_OBJECT for a parked arm (log.md Ch. 54). Perception
        describes what the cameras show; the task belongs to the planner.
        """
        context = f"FOCUS OBJECT: the {focus_object}"
        if reference_object:
            context += f"\nReference object (mention its position relative to the focus object): the {reference_object}"
        raw = self._generate(img_side, img_top, f"{PERCEPTION_SYSTEM_PROMPT}\n\n{context}\nDescribe the scene in valid JSON.")
        if not raw:
            return {}
        data = extract_json(raw)
        if data.get("visual_state"):
            data["visual_state"]["focus_object"] = focus_object
        return data
