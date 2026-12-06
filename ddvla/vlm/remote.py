"""
System 2: the VLM served from colab/vlm_server.py (default model Qwen/Qwen3-VL-8B-Instruct).

  plan_task()  once per task, and again on REPLAN: instruction + both views -> PICK / PLACE skills
  perceive()     in step mode, every decision cycle: what the cameras show about the current step's object.
                 It never chooses the next action; the decision layer does.
  choose_move()  setup B only, before every move in direction mode: both views + the move question -> the
                 raw answer, parsed by the caller. Here the VLM is the decision layer, as in a VLA.
  ground()       overhead view + object description -> box and mask (used by perception/grounding.py)
"""
import time
from typing import Any, Dict, List, Optional

from PIL import Image

from .client import VLMClient
from .parsing import extract_json
from .prompts import IMAGE_LABELS, MOVE_CHOICE_MAX_NEW_TOKENS, perception_prompt, planning_prompt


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

    def choose_move(self, img_side: Image.Image, img_top: Image.Image, prompt: str,
                    hint: Optional[str] = None) -> Dict[str, Any]:
        """
        {"ok", "text", "latency_s", "server_ms"}. ok is False only when the request failed, which is a server or
        tunnel problem rather than an answer. `hint` is for MockVLM and never sent. latency_s is the whole round
        trip the decision waited for; server_ms is the server's own time for the generation.
        """
        t0 = time.time()
        res = self.client.generate([img_side, img_top], prompt, image_labels=IMAGE_LABELS,
                                   max_new_tokens=MOVE_CHOICE_MAX_NEW_TOKENS)
        latency_s = round(time.time() - t0, 3)
        if not res or not res.get("success"):
            return {"ok": False, "text": "", "latency_s": latency_s, "error": "no answer from the VLM server"}
        return {"ok": True, "text": res.get("text") or "", "latency_s": latency_s,
                "server_ms": res.get("inference_time_ms")}

    def ground(self, image: Any, description: str) -> Optional[Dict[str, Any]]:
        return self.client.ground(image, description)
