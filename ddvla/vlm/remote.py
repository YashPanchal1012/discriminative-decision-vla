"""
System 2: the VLM served from colab/vlm_server.py (default model Qwen/Qwen3-VL-8B-Instruct).

  plan_task()  once per task, and again on REPLAN: instruction + both views -> PICK / PLACE skills
  perceive()   in step mode, every decision cycle: what the cameras show about the current step's object.
               It never chooses the next action; the decision layer does.
  ground()     overhead view + object description -> box and mask (used by perception/grounding.py)
"""
from typing import Any, Dict, List, Optional

from PIL import Image

from .client import VLMClient
from .parsing import extract_json
from .prompts import IMAGE_LABELS, perception_prompt, planning_prompt


class RemoteVLM:
    def __init__(self, url: str):
        if not url:
            raise ValueError("No VLM server URL. Pass --vlm_url or set VLM_URL (printed by colab/launch_vlm.py).")
        self.client = VLMClient(url)
        health = self.client.health()
        self.model_id = health.get("model_id") or "unknown"
        print(f"[VLM] Server {url}: status={health.get('status')}, model={self.model_id}")

    def health(self) -> Dict[str, Any]:
        return self.client.health()

    def _generate(self, img_side: Image.Image, img_top: Image.Image, prompt: str, max_new_tokens: int) -> str:
        """[side, top] views + prompt -> raw text ('' on failure)."""
        res = self.client.generate([img_side, img_top], prompt, image_labels=IMAGE_LABELS,
                                   max_new_tokens=max_new_tokens)
        return (res or {}).get("text", "") or ""

    def plan_task(self, img_side: Image.Image, img_top: Image.Image, instruction: str,
                  available_objects: List[str]) -> Dict[str, Any]:
        """Parsed JSON {"reasoning", "feasible", "reason", "steps"}, or {} on failure.
        Validation happens in planning.plan.parse_skills()."""
        raw = self._generate(img_side, img_top, planning_prompt(instruction, available_objects), max_new_tokens=512)
        if not raw:
            return {}
        data = extract_json(raw, perception=False)
        data.setdefault("_raw", raw[:400])
        return data

    def perceive(self, img_side: Image.Image, img_top: Image.Image, focus_object: str,
                 reference_object: Optional[str] = None) -> Dict[str, Any]:
        """{"reasoning": {...}, "visual_state": {...}} about `focus_object` (a display name), or {} on failure."""
        raw = self._generate(img_side, img_top, perception_prompt(focus_object, reference_object),
                             max_new_tokens=768)
        if not raw:
            return {}
        data = extract_json(raw)
        if data.get("visual_state"):
            data["visual_state"]["focus_object"] = focus_object
        return data

    def ground(self, image: Any, description: str) -> Optional[Dict[str, Any]]:
        return self.client.ground(image, description)
