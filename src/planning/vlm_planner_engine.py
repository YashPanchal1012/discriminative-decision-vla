"""
src/planning/vlm_planner_engine.py

Hierarchical High-Level Semantic Planner Engine (System 2) for the SO-101 robot arm.
Provides a unified interface across multiple VLM backends:
  - 'local_qwen': Resident 4-bit quantized Qwen2.5-VL-3B-Instruct in VRAM (~3.2 GB)
  - 'gemini': Google Gemini API (gemini-3.5-flash-lite, gemini-4-hydrogen, etc.)
  - 'openrouter': OpenRouter hosted models (Qwen2.5-VL-72B, Nemotron-3.5-VL, etc.)
  - 'colab': Remote Google Colab GPU node (NVIDIA L4 24GB) via ColabVLMClient
"""

import os
import sys
import json
from typing import Optional, List, Dict, Any
from PIL import Image

# Ensure planning directory is in import search path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from json_parser import extract_json


PLANNING_SYSTEM_PROMPT = """You are the High-Level Semantic Planner in a hierarchical Vision-Language-Action (VLA) robotic system controlling an SO-101 6-DOF robotic arm in a simulated manipulation environment.

You are provided with TWO complementary synchronized camera views:
- Camera View 1 (Side Profile): Clearly shows vertical elevation Z, table contact (table surface Z=0.80m), and lifting height.
- Camera View 2 (Top Overhead Birdview): Clearly shows horizontal X-Y table alignment, planar reach, and gripper jaws relative to the target object. Note: When hovering or descending directly above the target object, the gripper jaws will be centered directly over it and may enclose or cover it from above.

Tabletop Objects:
- Color-coded Cubes (Red, Green, Blue): 4cm x 4cm x 4cm (top face at Z ~ 0.84m, grasp elevation Z ~ 0.875m)
- Slender Yellow Pen: 10cm x 1.4cm x 1.4cm (top face at Z ~ 0.824m, grasp elevation Z ~ 0.815m - 0.835m)
- Soda Can: 7cm height, 3cm diameter (top face at Z ~ 0.89m, grasp elevation Z ~ 0.855m)

Environment Reference Coordinates:
- Table surface elevation: Z ~ 0.80 m
- Pre-grasp hover elevation: Z ~ 0.96 m
- Grasp elevation: Z ~ 0.815 m - 0.875 m
- Lifted elevation: Z >= 0.93 m

Decision Criteria for Sub-Goal Primitives:
1. "APPROACH_PRE_GRASP": Arm is in retracted/ready pose (Planar distance > 3cm or EEF Z > 1.05m). Gripper is not yet positioned over the target object. Needs to move directly above the target object.
2. "DESCEND_TO_OBJECT": Gripper is hovering directly above the target object (Planar error < 2.5cm, EEF Z ~ 0.95m - 1.00m) with open jaws. Needs to descend vertically to grasp level (Z ~ 0.815m - 0.875m).
3. "GRASP_OBJECT": Gripper is lowered to grasp level flanking both sides of the object with open jaws. Needs to actuate jaws to grasp.
4. "LIFT_OBJECT": Gripper jaws are clamped firmly on the object at table level. Needs to elevate vertically to hover height (Z ~ 0.96m).
5. "HOLD_STABLE": Gripper is elevated high (EEF Z > 0.92m) and jaws are clamped on the object holding it aloft in mid-air. Task successfully completed.
6. "RECOVERY_REOPEN": Grasp missed (gripper closed empty), or dropped while object remains on table. Needs to reopen gripper and re-align.

You MUST structure your response strictly as valid JSON with "reasoning" FIRST:
{
  "reasoning": {
    "side_view_elevation": "<Analyze elevation Z and vertical progress from Camera View 1>",
    "top_view_alignment": "<Analyze X-Y centering and jaw alignment from Camera View 2>",
    "gripper_status": "<Analyze jaw aperture: open, clamped on object, or closed empty>",
    "deduced_stage": "<Which manipulation stage was just completed and which is current?>"
  },
  "visual_state": {
    "gripper_status": "OPEN" | "CLAMPED" | "CLOSED",
    "arm_relation_to_cube": "READY_POSE" | "HOVERING_ABOVE_CUBE" | "AT_CUBE_LEVEL" | "LIFTED_WITH_CUBE" | "MISSED_ABOVE_CUBE",
    "cube_grasped": true | false
  },
  "current_stage": "INITIAL" | "APPROACHING" | "DESCENDING" | "GRASPING" | "LIFTING" | "COMPLETED" | "FAILED",
  "next_subgoal_intent": "APPROACH_PRE_GRASP" | "DESCEND_TO_OBJECT" | "GRASP_OBJECT" | "LIFT_OBJECT" | "HOLD_STABLE" | "RECOVERY_REOPEN",
  "is_task_complete": true | false
}
"""


class VLMPlannerEngine:
    """Wrapper managing in-memory 4-bit Qwen2.5-VL model inference, Gemini API, OpenRouter, or Colab."""

    def __init__(
        self,
        backend: str = "local_qwen",
        api_key: Optional[str] = None,
        vlm_model: str = "gemini-3.5-flash-lite",
        model_id: str = "qwen/qwen-2.5-vl-72b-instruct",
        local_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        colab_url: Optional[str] = None,
    ):
        self.backend = backend
        self.model = None
        self.processor = None
        self.api_key = api_key
        self.vlm_model = vlm_model
        self.model_id = model_id
        self.local_model_id = local_model_id
        self.colab_url = colab_url or os.environ.get("COLAB_VLM_URL")
        self._init_model()

    def _init_model(self):
        if self.backend == "local_qwen":
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
            except ImportError:
                from transformers import AutoModelForImageTextToText as ModelClass

            model_name = self.local_model_id
            print("\n" + "=" * 65)
            print(f"[Planner Init] Loading 4-bit {model_name} onto GPU (8GB VRAM Safe)...")
            print("=" * 65)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = ModelClass.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            print(f"[Planner Init] {model_name} initialized and resident in VRAM (~3.2 GB)!")
        elif self.backend == "gemini":
            self.api_key = (
                self.api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            if not self.api_key:
                raise ValueError(
                    "\n" + "=" * 70 + "\n"
                    "  [CRITICAL ERROR] No Gemini API key provided!\n"
                    "=" * 70 + "\n"
                    "Please provide your API key using one of the following methods:\n\n"
                    "  1. PowerShell (Current Session):\n"
                    "     $env:GEMINI_API_KEY = \"your_api_key_here\"\n\n"
                    "  2. Windows Permanent:\n"
                    "     [System.Environment]::SetEnvironmentVariable(\"GEMINI_API_KEY\", \"your_key\", \"User\")\n\n"
                    "  3. In a .env file in the workspace root:\n"
                    "     GEMINI_API_KEY=your_key\n\n"
                    "  4. Directly via command-line argument:\n"
                    "     python src/so101_interactive_planner.py --api_key \"your_key\"\n"
                    "=" * 70
                )
            print(f"[Planner Init] Connected to Google Gemini API (model: {self.vlm_model}).")
        elif self.backend == "openrouter":
            self.api_key = self.api_key or os.environ.get("OPENROUTER_API_KEY")
            if not self.api_key:
                raise ValueError(
                    "\n[Planner Init Error] No OpenRouter API key found! Please set OPENROUTER_API_KEY or pass via --api_key."
                )
            print(f"[Planner Init] Connected to OpenRouter API (model: {self.model_id}).")
        elif self.backend == "colab":
            self.colab_url = self.colab_url or os.environ.get("COLAB_VLM_URL")
            if not self.colab_url:
                raise ValueError(
                    "\n[Planner Init Error] No Colab VLM URL provided! Pass --colab_url or set COLAB_VLM_URL."
                )
            print(f"[Planner Init] Connected to remote Colab Qwen2.5-VL server at {self.colab_url}")

    def query(
        self,
        img_side: Image.Image,
        img_top: Image.Image,
        instruction: str,
        eef_pos: List[float],
        gripper_qpos: float,
        target_xy: Optional[List[float]] = None,
        err_xy_mm: float = 0.0,
        is_aligned: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a multimodal reasoning pass over synchronized side and top views.
        Returns a structured semantic plan dictionary.
        """
        state_str = (
            "OPEN"
            if gripper_qpos > 0.8
            else ("CLAMPED ON CUBE" if gripper_qpos > 0.1 else "CLOSED EMPTY")
        )
        if target_xy is not None:
            align_str = f"Planar Alignment Error: {err_xy_mm:.1f} mm (STATUS: {'ALIGNED DIRECTLY ABOVE TARGET CUBE' if is_aligned else 'NOT YET ALIGNED'})"
            target_str = f"- Target Object Grounded Coordinates: [{target_xy[0]:.3f}, {target_xy[1]:.3f}] m"
        else:
            align_str = "Planar Alignment Error: Unknown (Target not grounded)"
            target_str = "- Target Object Grounded Coordinates: Unknown"

        user_prompt = (
            f"User Instruction: {instruction}\n"
            f"Current Robot Proprioceptive & Localization Telemetry:\n"
            f"{target_str}\n"
            f"- End-Effector Position (X, Y, Z): [{eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f}] m (Table surface Z=0.80m)\n"
            f"- Alignment: {align_str}\n"
            f"- Gripper Joint Position: {gripper_qpos:.3f} ({state_str})\n"
            f"Analyze both camera views and telemetry, perform step-by-step reasoning in JSON, and output the next sub-goal intent."
        )

        full_prompt = f"{PLANNING_SYSTEM_PROMPT}\n\n{user_prompt}"

        if self.backend == "local_qwen":
            import torch
            from qwen_vl_utils import process_vision_info

            # Downscale slightly to 384x384 to reduce vision token count
            side_res = img_side.resize((384, 384), Image.Resampling.BILINEAR)
            top_res = img_top.resize((384, 384), Image.Resampling.BILINEAR)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Camera View 1 (Side Profile - Vertical Elevation & Clearance):"},
                        {"type": "image", "image": side_res},
                        {"type": "text", "text": "Camera View 2 (Top Overhead Birdview - Planar X-Y Centering & Alignment):"},
                        {"type": "image", "image": top_res},
                        {"type": "text", "text": full_prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)

            trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            return extract_json(output_text)

        elif self.backend == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key)
            target_model = getattr(self, "vlm_model", "gemini-flash-lite-latest")
            response = client.models.generate_content(
                model=target_model,
                contents=[img_side, img_top, full_prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
            return json.loads(response.text)

        elif self.backend == "openrouter":
            import base64
            import io
            from openai import OpenAI

            def to_b64(im):
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                return base64.b64encode(buf.getvalue()).decode("utf-8")

            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key or os.environ.get("OPENROUTER_API_KEY"),
            )
            b64_side = to_b64(img_side)
            b64_top = to_b64(img_top)
            target_model = getattr(self, "model_id", "qwen/qwen-2.5-vl-72b-instruct")

            response = client.chat.completions.create(
                model=target_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Camera View 1 (Side Profile - Vertical Elevation & Clearance):"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_side}"}},
                            {"type": "text", "text": "Camera View 2 (Top Overhead Birdview - Planar X-Y Centering & Alignment):"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_top}"}},
                            {"type": "text", "text": full_prompt},
                        ],
                    }
                ],
                temperature=0.1,
            )
            raw = response.choices[0].message.content.strip()
            return extract_json(raw)

        elif self.backend == "colab":
            try:
                from colab_vlm_client import ColabVLMClient
            except ImportError:
                from planning.colab_vlm_client import ColabVLMClient

            c_client = ColabVLMClient(endpoint_url=self.colab_url)
            telemetry = {
                "eef_elevation": eef_pos[2],
                "gripper_aperture": gripper_qpos,
                "planar_error_mm": err_xy_mm,
                "is_aligned": is_aligned,
            }
            res = c_client.plan(img_top, img_side, instruction, telemetry)
            plan_obj = None
            if res and res.get("plan"):
                plan_obj = res["plan"]
            elif res and res.get("raw_output"):
                import re
                match = re.search(r"```json\s*(\{.*?\})\s*```", res["raw_output"], re.DOTALL)
                if match:
                    try:
                        plan_obj = json.loads(match.group(1))
                    except Exception:
                        pass
            if plan_obj is None:
                return {}

            # Normalize keys across schemas
            if "next_subgoal_intent" not in plan_obj:
                for k in ["proposed_subgoal", "subgoal", "intent", "action"]:
                    if k in plan_obj:
                        plan_obj["next_subgoal_intent"] = plan_obj[k]
                        break
            if "current_stage" not in plan_obj:
                for k in ["manipulation_stage", "stage"]:
                    if k in plan_obj:
                        plan_obj["current_stage"] = plan_obj[k]
                        break
            if "is_task_complete" not in plan_obj:
                plan_obj["is_task_complete"] = False
            return plan_obj

        return {}
