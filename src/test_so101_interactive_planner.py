"""
Interactive Real-Time Robosuite Session with Integrated VLM Semantic Planning.
Allows the user to teleoperate the SO-101 robot arm in an active 3D MuJoCo window
and prompt the Qwen3-VL-8B High-Level Semantic Planner on demand:

Controls:
  - Joint 1 (Shoulder Pan):   Left / Right Arrow
  - Joint 2 (Shoulder Lift):  Up / Down Arrow
  - Joint 3 (Elbow Flex):     A / D
  - Joint 4 (Wrist Flex):     W / S
  - Joint 5 (Wrist Roll):     E / R
  - Gripper:                  Spacebar or 'G' (Toggle Open / Closed)
  - Reset:                    Q
  - PLAN (Query VLM):         P (Captures snapshot and emits sub-goal intent)
  - CUSTOM PROMPT:            T (Type a custom question/instruction for the VLM)
  - Exit:                     Ctrl+C in terminal
"""
import os
import sys
import time
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any
import numpy as np
from PIL import Image
from pynput.keyboard import Key, Listener

# Locate repository root and .env file
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_FILE = os.path.join(REPO_ROOT, ".env")

# 1. Try python-dotenv with explicit path
try:
    from dotenv import load_dotenv
    if os.path.exists(ENV_FILE):
        load_dotenv(dotenv_path=ENV_FILE, override=True)
except ImportError:
    pass

# 2. Manual fallback parser to guarantee .env is loaded regardless of CWD or package installation
if os.path.exists(ENV_FILE):
    try:
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'").strip('"')
                    if k and (k not in os.environ or not os.environ[k]):
                        os.environ[k] = v
    except Exception:
        pass

# Robosuite imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "robosuite")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "planning")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "controllers")))
import robosuite as suite
from robosuite.controllers import load_part_controller_config
from h2o_decision_client import H2ODecisionClient
from laya_decision_client import LayaDecisionClient
from primitive_controller import SO101PrimitiveController, OverheadVisualGrounding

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


def extract_json(raw_text: str) -> dict:
    """Robustly extracts JSON from model output with brace tracking, syntax repair, and fallback."""
    import re
    cleaned = raw_text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json")[1].split("```")[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```")[1].split("```")[0].strip()

    start_idx = cleaned.find("{")
    if start_idx == -1:
        start_idx = 0

    in_string = False
    escape = False
    brace_depth = 0
    root_end_idx = -1

    for i in range(start_idx, len(cleaned)):
        char = cleaned[i]
        if escape:
            escape = False
            continue
        if char == '\\':
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char == '{':
                brace_depth += 1
            elif char == '}':
                brace_depth -= 1
                if brace_depth == 0:
                    root_end_idx = i
                    break

    if root_end_idx != -1:
        candidate = cleaned[start_idx : root_end_idx + 1]
    else:
        candidate = cleaned[start_idx:]

    def ensure_keys(d: dict) -> dict:
        if not isinstance(d, dict):
            d = {}
        if "next_subgoal_intent" not in d:
            intent_match = re.search(r'"next_subgoal_intent"\s*:\s*"([^"]+)"', raw_text)
            if intent_match:
                d["next_subgoal_intent"] = intent_match.group(1).strip()
            else:
                for prim in ["APPROACH_PRE_GRASP", "DESCEND_TO_OBJECT", "GRASP_OBJECT", "LIFT_OBJECT", "HOLD_STABLE", "RECOVERY_REOPEN"]:
                    if prim in raw_text:
                        d["next_subgoal_intent"] = prim
                        break
                else:
                    d["next_subgoal_intent"] = "APPROACH_PRE_GRASP"
        if "current_stage" not in d:
            stage_match = re.search(r'"current_stage"\s*:\s*"([^"]+)"', raw_text)
            d["current_stage"] = stage_match.group(1).strip() if stage_match else "INITIAL"
        if "is_task_complete" not in d:
            complete_match = re.search(r'"is_task_complete"\s*:\s*(true|false)', raw_text, re.IGNORECASE)
            d["is_task_complete"] = (complete_match.group(1).lower() == "true") if complete_match else False
        if "visual_state" not in d:
            d["visual_state"] = {}
        if "reasoning" not in d:
            d["reasoning"] = {"raw": raw_text[:200]}
        return d

    # 1. Direct parse attempt
    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return ensure_keys(data)
    except Exception:
        pass

    # 2. Clean trailing commas: , \s* } -> } and , \s* ] -> ]
    sub = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        data = json.loads(sub)
        if isinstance(data, dict):
            return ensure_keys(data)
    except Exception:
        pass

    # 3. Handle truncated JSON by closing open quotes and braces
    in_string = False
    escape = False
    open_braces = []
    for char in sub:
        if escape:
            escape = False
            continue
        if char == '\\':
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char in '{[':
                open_braces.append('}' if char == '{' else ']')
            elif char in '}]':
                if open_braces:
                    open_braces.pop()

    repaired = sub
    if in_string:
        repaired += '"'
    repaired = re.sub(r"[,:\s]+$", "", repaired)
    while open_braces:
        repaired += open_braces.pop()

    try:
        data = json.loads(repaired)
        if isinstance(data, dict):
            return ensure_keys(data)
    except Exception:
        pass

    # 4. Fallback: Regex extraction of critical fields
    print(f"[Planner Warning] JSON parse failed on raw output; extracting fields via regex...")
    return ensure_keys({})


class SO101InteractiveKeyboard:
    """Teleoperation keyboard listener with Planner trigger keys ('P' and 'T')."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self._pressed_keys = set()
        self._reset_requested = False
        self._plan_requested = False
        self._custom_prompt_requested = False
        self._execute_requested = False
        self.pending_target = None
        self.gripper_closed = False
        self.target_qpos = np.array([0.80, -0.30, 0.80, -0.30, 0.0], dtype=float)
        self.joint_limits = [
            (-1.9199, 1.9199),  # J0
            (-0.5, 1.5),        # J1
            (-0.5, 1.5),        # J2
            (-0.2, 1.6),        # J3
            (-2.7, 2.8),        # J4
        ]

        self.listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()

    def sync_qpos(self, qpos: np.ndarray, gripper_closed: Optional[bool] = None):
        """Synchronizes device's internal target joint positions with actual physical robot pose."""
        self.target_qpos = np.array(qpos[:5], dtype=float).copy()
        if gripper_closed is not None:
            self.gripper_closed = gripper_closed

    @staticmethod
    @staticmethod
    def _normalize_key(key):
        # 1. Windows Numpad virtual key codes
        if hasattr(key, "vk") and key.vk is not None:
            vk_map = {
                96: "num_0", 97: "num_1", 98: "num_2", 99: "num_3",
                100: "num_4", 101: "num_5", 102: "num_6", 103: "num_7",
                104: "num_8", 105: "num_9", 106: "num_mul", 107: "num_add",
                109: "num_sub", 110: "num_dot", 111: "num_div"
            }
            if key.vk in vk_map:
                return vk_map[key.vk]

        # 2. Key character matching
        if hasattr(key, "char") and key.char is not None:
            char_map = {
                "0": "num_0", "1": "num_1", "2": "num_2", "3": "num_3",
                "4": "num_4", "5": "num_5", "6": "num_6", "7": "num_7",
                "8": "num_8", "9": "num_9", "+": "num_add", "-": "num_sub",
                "*": "num_mul", "/": "num_div", ".": "num_dot"
            }
            if key.char in char_map:
                return char_map[key.char]
            return key.char.lower()

        # 3. Special keys when NumLock is off
        numlock_off_map = {
            Key.insert: "num_0",
            Key.end: "num_1",
            Key.down: "num_2",
            Key.page_down: "num_3",
            Key.left: "num_4",
            Key.right: "num_6",
            Key.home: "num_7",
            Key.up: "num_8",
            Key.page_up: "num_9",
            Key.delete: "num_dot",
        }
        if key in numlock_off_map:
            return numlock_off_map[key]

        return key

    def _on_press(self, key):
        norm_key = self._normalize_key(key)
        if norm_key in ("q", "num_dot"):
            self._reset_requested = True
        elif norm_key in ("p", "num_5"):
            self._plan_requested = True
        elif norm_key == "t":
            self._custom_prompt_requested = True
        elif norm_key in ("x", "num_add") or key == Key.enter:
            self._execute_requested = True
        elif norm_key in ("num_0", "g") or key == Key.space:
            self.gripper_closed = not self.gripper_closed
        elif norm_key == "1":
            self.pending_target = "red"
        elif norm_key == "2":
            self.pending_target = "green"
        elif norm_key == "3":
            self.pending_target = "blue"
        elif norm_key in ("4", "y"):
            self.pending_target = "yellow"
        elif norm_key in ("5", "c"):
            self.pending_target = "soda"
        else:
            self._pressed_keys.add(norm_key)

    def _on_release(self, key):
        norm_key = self._normalize_key(key)
        self._pressed_keys.discard(norm_key)

    def check_target_switch(self) -> Optional[str]:
        if self.pending_target is not None:
            t = self.pending_target
            self.pending_target = None
            return t
        return None

    def check_plan_trigger(self) -> bool:
        if self._plan_requested:
            self._plan_requested = False
            return True
        return False

    def check_prompt_trigger(self) -> bool:
        if self._custom_prompt_requested:
            self._custom_prompt_requested = False
            return True
        return False

    def check_execute_trigger(self) -> bool:
        if self._execute_requested:
            self._execute_requested = False
            return True
        return False

    def reset_state(self):
        self._reset_requested = False
        self._pressed_keys.clear()

    def get_action(self) -> Optional[np.ndarray]:
        if self._reset_requested:
            self._reset_requested = False
            return None

        step_size = 0.02 * self.speed

        # J1: Shoulder pan (Numpad 4/6 or Left/Right Arrow)
        if Key.left in self._pressed_keys or "num_4" in self._pressed_keys:
            self.target_qpos[0] += step_size
        if Key.right in self._pressed_keys or "num_6" in self._pressed_keys:
            self.target_qpos[0] -= step_size

        # J2: Shoulder lift (Numpad 8/2 or Up/Down Arrow)
        if Key.up in self._pressed_keys or "num_8" in self._pressed_keys:
            self.target_qpos[1] -= step_size
        if Key.down in self._pressed_keys or "num_2" in self._pressed_keys:
            self.target_qpos[1] += step_size

        # J3: Elbow flex (Numpad 7/1 or A/D)
        if "a" in self._pressed_keys or "num_7" in self._pressed_keys:
            self.target_qpos[2] -= step_size
        if "d" in self._pressed_keys or "num_1" in self._pressed_keys:
            self.target_qpos[2] += step_size

        # J4: Wrist flex (Numpad 9/3 or W/S)
        if "w" in self._pressed_keys or "num_9" in self._pressed_keys:
            self.target_qpos[3] -= step_size
        if "s" in self._pressed_keys or "num_3" in self._pressed_keys:
            self.target_qpos[3] += step_size

        # J5: Wrist roll (Numpad -/+ or / / * or E/R)
        if "e" in self._pressed_keys or "num_div" in self._pressed_keys or "num_sub" in self._pressed_keys:
            self.target_qpos[4] -= step_size
        if "r" in self._pressed_keys or "num_mul" in self._pressed_keys or "num_add" in self._pressed_keys:
            self.target_qpos[4] += step_size

        # Enforce joint limits
        for i in range(5):
            self.target_qpos[i] = float(np.clip(self.target_qpos[i], self.joint_limits[i][0], self.joint_limits[i][1]))

        # SO-101 gripper: -1.0 is closed, 1.0 is open
        gripper_action = -1.0 if self.gripper_closed else 1.0
        return np.array([*self.target_qpos, gripper_action])

    def stop(self):
        self.listener.stop()


class VLMPlannerEngine:
    """Wrapper managing in-memory 4-bit Qwen2.5-VL-3B model inference, Gemini API, or OpenRouter."""

    def __init__(
        self,
        backend: str = "local_qwen",
        api_key: str = None,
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
                    "  2. Windows Permanent (Survives terminal restarts):\n"
                    "     [System.Environment]::SetEnvironmentVariable(\"GEMINI_API_KEY\", \"your_key\", \"User\")\n\n"
                    "  3. In a .env file in the workspace root:\n"
                    "     GEMINI_API_KEY=your_key\n\n"
                    "  4. Directly via command-line argument:\n"
                    "     python src/test_so101_interactive_planner.py --api_key \"your_key\"\n"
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
        eef_pos: list,
        gripper_qpos: float,
        target_xy: Optional[list] = None,
        err_xy_mm: float = 0.0,
        is_aligned: bool = False,
    ) -> dict:
        state_str = "OPEN" if gripper_qpos > 0.8 else ("CLAMPED ON CUBE" if gripper_qpos > 0.1 else "CLOSED EMPTY")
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

            # Downscale slightly to 384x384 to cut vision tokens by ~50% for high-speed inference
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
                from planning.colab_vlm_client import ColabVLMClient
            except ImportError:
                from src.planning.colab_vlm_client import ColabVLMClient
            c_client = ColabVLMClient(endpoint_url=self.colab_url)
            telemetry = {
                "eef_elevation": eef_pos[2],
                "gripper_aperture": gripper_qpos,
                "planar_error_mm": err_xy_mm,
                "is_aligned": is_aligned,
            }
            res = c_client.plan(img_top, img_side, instruction, telemetry)
            if res and res.get("plan"):
                return res["plan"]
            elif res and res.get("raw_output"):
                import re
                match = re.search(r"```json\s*(\{.*?\})\s*```", res["raw_output"], re.DOTALL)
                if match:
                    try:
                        return json.loads(match.group(1))
                    except Exception:
                        pass
            return {}


def print_plan_banner(plan: dict, decision_res: Optional[Any], elapsed: float, query_id: int):
    print("\n" + "=" * 70)
    print(f"  VLM HIGH-LEVEL SEMANTIC PLAN #{query_id} (Latency: {elapsed:.2f}s)")
    print("=" * 70)
    reasoning = plan.get("reasoning", {})
    if isinstance(reasoning, dict):
        print("  [Step-by-Step Physical Analysis]:")
        for k, v in reasoning.items():
            clean_k = k.replace("_", " ").title()
            print(f"    - {clean_k}: {v}")
    else:
        print(f"  Reasoning: {reasoning}")

    visual_state = plan.get("visual_state", {})
    print(f"  Visual State:         {visual_state}")
    print(f"  Detected Stage:       {plan.get('current_stage')}")
    print(f"  VLM Proposed Intent:  >>> {plan.get('next_subgoal_intent')} <<<")
    print(f"  Task Complete:        {plan.get('is_task_complete')}")

    if decision_res:
        decisions_to_show = []
        if isinstance(decision_res, dict) and decision_res.get("success"):
            decisions_to_show.append(decision_res)
        elif isinstance(decision_res, list):
            decisions_to_show.extend([d for d in decision_res if d and d.get("success")])

        for dec in decisions_to_show:
            backend_label = "Laya (ModernBERT System 1)" if dec.get("backend") == "laya" else "H2O-Lightning Discriminative Decision Layer"
            print(f"\n  [{backend_label}]")
            print(f"  Decision Latency: {dec.get('latency_ms', 0):.1f} ms")
            print(f"  Winner Primitive: >>> {dec.get('choice')} <<< (Confidence: {dec.get('confidence', 0):.2%})")
            print("  Calibrated Action Primitive Probabilities:")
            probs = dec.get("probabilities", {})
            for prim, p in probs.items():
                bar = "█" * int(p * 25)
                marker = " ◄── WINNER" if prim == dec.get("choice") else ""
                print(f"    {prim:<20} {p:>6.2%} | {bar}{marker}")
    print("=" * 70 + "\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Live Robosuite session with real-time VLM planner.")
    parser.add_argument("--backend", choices=["local_qwen", "gemini", "openrouter", "colab", "none"], default="gemini")
    parser.add_argument("--colab_url", type=str, default=None, help="Remote Colab VLM server endpoint URL")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--model_id", type=str, default="qwen/qwen-2.5-vl-72b-instruct", help="Model slug for OpenRouter (e.g. qwen/qwen-2.5-vl-72b-instruct or nvidia/nemotron-3.5-super-vl:free)")
    parser.add_argument("--env", choices=["single", "multi"], default="multi", help="Table setup: 'multi' (Red, Green, Blue) or 'single' (1 Red cube)")
    parser.add_argument("--decision_backend", choices=["laya", "h2o", "both", "none"], default="laya", help="Discriminative decision layer: 'laya' (native ModernBERT), 'h2o' (llama-server), 'both', or 'none'")
    parser.add_argument("--vlm_model", type=str, default="gemini-3.5-flash-lite", help="Gemini model slug (default: 'gemini-3.5-flash-lite' for ~2s latency; 'gemini-4-hydrogen' for deep reasoning)")
    parser.add_argument("--local_model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct", help="Hugging Face model ID for local VLM (default: 'Qwen/Qwen2.5-VL-3B-Instruct')")
    parser.add_argument("--auto", action="store_true", help="Automatically execute winner primitives in closed-loop until task completion")
    parser.add_argument("--target_color", choices=["red", "green", "blue", "yellow", "pen", "can", "soda"], default="red", help="Initial target object (default: 'red')")
    parser.add_argument(
        "--perception",
        choices=["hsv", "vlm", "hybrid"],
        default="hsv",
        help="Target perception method: 'hsv' (classical color thresholding), 'vlm' (zero-shot visual grounding from raw RGB), or 'hybrid' (VLM with HSV fallback)",
    )
    args = parser.parse_args()

    # 1. Initialize Controller
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [0, 2000]
    joint_config["kp"] = 600
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    # 2. Make Robosuite Environment
    if args.env == "multi":
        from environments.multi_object_lift import MultiObjectLift
        print("[Robosuite] Launching Multi-Object Lift simulation (Red/Green/Blue cubes, Yellow Pen, Soda Can) with SO-101 arm...")
        env = MultiObjectLift(
            robots="SO101",
            has_renderer=True,            # Onscreen interactive GLFW window
            has_offscreen_renderer=True, # Offscreen capture for VLM
            use_camera_obs=False,        # Keeps 20 FPS high-speed step loop
            camera_names=["sideview", "birdview"],
            camera_heights=512,
            camera_widths=512,
            render_camera=None,          # Free camera for mouse navigation
            control_freq=20,
            horizon=10_000_000,          # Continuous interactive session
            controller_configs=controller_configs,
        )
    else:
        print("[Robosuite] Launching Lift simulation with SO-101 arm (Single Red Cube)...")
        env = suite.make(
            env_name="Lift",
            robots="SO101",
            has_renderer=True,            # Onscreen interactive GLFW window
            has_offscreen_renderer=True, # Offscreen capture for VLM
            use_camera_obs=False,        # Keeps 20 FPS high-speed step loop
            camera_names=["sideview", "birdview"],
            camera_heights=512,
            camera_widths=512,
            render_camera=None,          # Free camera for mouse navigation
            control_freq=20,
            horizon=10_000_000,          # Continuous interactive session
            controller_configs=controller_configs,
        )

    site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
    device = SO101InteractiveKeyboard(speed=1.0)
    obs = env.reset()
    device.sync_qpos(env.sim.data.qpos[env.robots[0].joint_indexes], gripper_closed=False)

    # Resolve API Key for VLM Planner / Perception
    api_key = args.api_key
    if args.backend == "gemini" or args.perception in ["vlm", "hybrid"]:
        api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
    elif args.backend == "openrouter":
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")

    # Initialize Primitive Motion Controller with selected perception backend
    visual_grounding = OverheadVisualGrounding(
        perception_mode=args.perception,
        vlm_model=args.vlm_model,
        api_key=api_key,
        colab_url=args.colab_url,
    )
    controller = SO101PrimitiveController(env, visual_grounding=visual_grounding)
    print(f"[Controller] Initialized SO101PrimitiveController with perception mode: '{args.perception.upper()}'")
    last_winner_primitive = None
    current_target_color = args.target_color
    auto_trigger_pending = bool(args.auto)

    # 3. Initialize Planner Engine
    planner = None
    executor = ThreadPoolExecutor(max_workers=1)
    query_counter = 0
    active_future = None

    if args.backend != "none":
        planner = VLMPlannerEngine(
            backend=args.backend,
            api_key=api_key,
            vlm_model=args.vlm_model,
            model_id=args.model_id,
            local_model_id=args.local_model_id,
            colab_url=args.colab_url,
        )

    # 4. Initialize Decision Client(s)
    laya_client = None
    h2o_client = None
    if args.decision_backend in ["laya", "both"]:
        try:
            laya_client = LayaDecisionClient()
            print("[Laya Decision Layer] Active (Native PyTorch ModernBERT on GPU)")
        except Exception as e:
            print(f"[Laya Decision Layer] Failed to initialize: {e}")

    if args.decision_backend in ["h2o", "both"]:
        h2o_client = H2ODecisionClient()
        if h2o_client.is_healthy():
            print("[H2O Decision Layer] Connected to http://localhost:8080/v1/systemone (Active)")
        else:
            print("[H2O Decision Layer] Offline (start llama-server on port 8080 to enable)")

    def _run_decisions(plan_dict, pos, grip):
        results = []
        state_kwargs = {
            "visual_state": plan_dict.get("visual_state", {}),
            "reasoning": plan_dict.get("reasoning", {}),
            "telemetry": {"eef_z": pos[2], "gripper_qpos": grip},
            "current_stage": plan_dict.get("current_stage"),
            "vlm_proposed_intent": plan_dict.get("next_subgoal_intent"),
        }
        if laya_client and laya_client.is_healthy():
            results.append(laya_client.decide_action_primitive(**state_kwargs))
        if h2o_client and h2o_client.is_healthy():
            results.append(h2o_client.decide_action_primitive(**state_kwargs))

        if len(results) == 1:
            return results[0]
        elif len(results) > 1:
            return results
        return None

    def format_instruction(target_desc: str) -> str:
        t = target_desc.lower()
        if "pen" in t or "yellow" in t:
            return "Pick up the yellow pen and lift it up"
        elif "can" in t or "soda" in t or "coke" in t:
            return "Pick up the soda can and lift it up"
        elif "green" in t:
            return "Pick up the green cube and lift it up"
        elif "blue" in t:
            return "Pick up the blue cube and lift it up"
        else:
            return "Pick up the red cube and lift it up"

    print("\n" + "=" * 70)
    print("  INTERACTIVE SESSION READY! (Single Continuous Session)")
    print("=" * 70)
    print("NUMPAD CONTROLS (Recommended - Zero conflict with 3D window):")
    print("  - Joint 1 (Shoulder Pan):   Numpad 4 (Left) / Numpad 6 (Right)")
    print("  - Joint 2 (Shoulder Lift):  Numpad 8 (Up)   / Numpad 2 (Down)")
    print("  - Joint 3 (Elbow Flex):     Numpad 7 (Bend) / Numpad 1 (Extend)")
    print("  - Joint 4 (Wrist Flex):     Numpad 9 (Up)   / Numpad 3 (Down)")
    print("  - Joint 5 (Wrist Roll):     Numpad - (CCW)  / Numpad + (CW)")
    print("  - Gripper (Toggle):         Numpad 0")
    print("  - Reset Scene:              Numpad .")
    print("  - Trigger VLM Plan:         Numpad 5 (or 'P')")
    print("  - Execute Winner Primitive: Numpad + (or 'X' / Enter)")
    print("\nTARGET SWITCHING KEYS (Press anytime to switch active target):")
    print("  - Key '1': 🔴 Red Cube")
    print("  - Key '2': 🟢 Green Cube")
    print("  - Key '3': 🔵 Blue Cube")
    print("  - Key '4' (or 'Y'): 🟡 Yellow Pen (with oriented grasp)")
    print("  - Key '5' (or 'C'): 🥤 Soda Can")
    print("\nSTANDARD CONTROLS (Use with terminal focused):")
    print("  - Joint 1: Left / Right Arrow | Joint 2: Up / Down Arrow")
    print("  - Joint 3: A / D              | Joint 4: W / S")
    print("  - Joint 5: E / R              | Gripper: Spacebar / G")
    print("  - Trigger Plan: P             | Execute Primitive: X / Enter")
    print("  - Custom Prompt: T            | Reset Scene: Q")
    print("\nMuJoCo 3D Viewer Controls (Mouse):")
    print("  - Left-Click + Drag: Rotate 3D camera | Scroll: Zoom")
    print("=" * 70 + "\n")

    step = 0
    try:
        while True:
            start_time = time.time()
            step += 1

            action = device.get_action()

            # Handle reset
            if action is None:
                print("\n[Simulator] Manual reset triggered...")
                obs = env.reset()
                device.reset_state()
                continue

            # Check dynamic target switch key
            new_target = device.check_target_switch()
            if new_target is not None and new_target != current_target_color:
                current_target_color = new_target
                controller.cached_target_xy = None
                controller.cached_target_yaw = 0.0
                print(f"\n[Target Switched] Active object: >>> {current_target_color.upper()} <<<")
                print(f"                 Default command: '{format_instruction(current_target_color)}'\n")

            # Check if previous background VLM query completed
            if active_future is not None and active_future.done():
                try:
                    plan, decision_res, elapsed, q_id = active_future.result()
                    print_plan_banner(plan, decision_res, elapsed, q_id)

                    # Extract winner primitive with System 1 / System 2 Confidence Arbitration
                    last_winner_primitive = None
                    vlm_intent = plan.get("next_subgoal_intent")
                    sys1_choice = None
                    sys1_conf = 0.0

                    if isinstance(decision_res, dict):
                        sys1_choice = decision_res.get("choice")
                        sys1_conf = decision_res.get("confidence", 0.0)
                    elif isinstance(decision_res, list) and len(decision_res) > 0 and decision_res[0]:
                        sys1_choice = decision_res[0].get("choice")
                        sys1_conf = decision_res[0].get("confidence", 0.0)

                    # Arbitration: Only override VLM with System 1 if System 1 has confident calibration (>= 45%)
                    CONFIDENCE_THRESHOLD = 0.45
                    if sys1_choice and sys1_conf >= CONFIDENCE_THRESHOLD:
                        last_winner_primitive = sys1_choice
                        print(f"  [Arbitration] System 1 Confident ({sys1_conf:.1%}) -> Selecting >>> {last_winner_primitive} <<<")
                    elif vlm_intent:
                        last_winner_primitive = vlm_intent
                        if sys1_choice:
                            print(f"  [Arbitration] System 1 Low Confidence ({sys1_conf:.1%}) -> Following VLM Intent: >>> {last_winner_primitive} <<<")
                        else:
                            print(f"  [Arbitration] Following VLM Intent: >>> {last_winner_primitive} <<<")
                    else:
                        last_winner_primitive = sys1_choice or "APPROACH_PRE_GRASP"

                    # Anti-Loop Progression Guard: Check physical robot telemetry to advance stage
                    eef_now = env.sim.data.site_xpos[site_id].copy()
                    grip_q_now = controller.get_gripper_qpos()
                    target_cached = controller.cached_target_xy
                    planar_err_m = np.linalg.norm(eef_now[:2] - np.array(target_cached)) if target_cached is not None else 999.0

                    if last_winner_primitive == "APPROACH_PRE_GRASP" and planar_err_m < 0.025 and abs(eef_now[2] - controller.ELEVATION_HOVER) < 0.040 and grip_q_now > 0.8:
                        print(f"  [Progression Guard] Arm is already hovering above target ({planar_err_m*1000:.1f}mm error). Advancing >>> DESCEND_TO_OBJECT <<<")
                        last_winner_primitive = "DESCEND_TO_OBJECT"
                    elif last_winner_primitive == "DESCEND_TO_OBJECT" and eef_now[2] <= (controller.cached_grasp_z + 0.065) and grip_q_now > 0.8:
                        print(f"  [Progression Guard] Arm is lowered at grasp elevation Z={eef_now[2]:.3f}m. Advancing >>> GRASP_OBJECT <<<")
                        last_winner_primitive = "GRASP_OBJECT"
                    elif last_winner_primitive == "GRASP_OBJECT" and grip_q_now > -0.173:
                        print(f"  [Progression Guard] Object clamped in jaws (servo={grip_q_now:.3f}). Advancing >>> LIFT_OBJECT <<<")
                        last_winner_primitive = "LIFT_OBJECT"
                    elif last_winner_primitive == "LIFT_OBJECT" and eef_now[2] >= 0.915 and grip_q_now > -0.173:
                        print(f"  [Progression Guard] Object elevated to Z={eef_now[2]:.3f}m. Advancing >>> HOLD_STABLE <<<")
                        last_winner_primitive = "HOLD_STABLE"

                    print(f"  >>> Next Action: [{last_winner_primitive}] (Press 'X' or Enter to execute) <<<\n")

                    # Handle Auto Mode
                    if args.auto and last_winner_primitive:
                        print(f"[AUTO EXECUTION] Executing winner primitive: >>> {last_winner_primitive} <<< (Target: {current_target_color})...")
                        exec_res = controller.execute_primitive(
                            last_winner_primitive,
                            target_color=current_target_color,
                        )
                        print(f"[AUTO EXECUTION] Result: {exec_res}\n")
                        device.sync_qpos(
                            env.sim.data.qpos[env.robots[0].joint_indexes],
                            gripper_closed=(controller.get_gripper_qpos() < 0.8),
                        )
                        if last_winner_primitive == "HOLD_STABLE":
                            print("\n" + "=" * 65)
                            print(f"  [TASK COMPLETE] Object '{current_target_color.upper()}' lifted and held stable! Auto session finished.")
                            print("=" * 65 + "\n")
                            auto_trigger_pending = False
                        elif not plan.get("is_task_complete"):
                            time.sleep(0.5)
                            auto_trigger_pending = True
                except Exception as e:
                    print(f"\n[Planner Error] Query failed: {e}")
                active_future = None

            # Handle Manual Primitive Execution Trigger ('X', Enter, or Numpad +)
            if device.check_execute_trigger():
                if last_winner_primitive is not None:
                    print(f"\n[Manual Execution] Executing winner primitive: >>> {last_winner_primitive} <<< (Target: {current_target_color})...")
                    exec_res = controller.execute_primitive(
                        last_winner_primitive,
                        target_color=current_target_color,
                    )
                    print(f"[Manual Execution] Result: {exec_res}\n")
                    device.sync_qpos(
                        env.sim.data.qpos[env.robots[0].joint_indexes],
                        gripper_closed=(controller.get_gripper_qpos() < 0.8),
                    )
                    last_winner_primitive = None
                else:
                    print("\n[Manual Execution] No pending winner primitive! Press 'P' to query planner first.")

            # Handle Plan Trigger ('P', Numpad 5, or Auto-Trigger)
            trigger_plan = device.check_plan_trigger() or auto_trigger_pending
            if trigger_plan:
                auto_trigger_pending = False
                if planner is None:
                    print("\n[Planner] Backend is disabled (--backend none).")
                elif active_future is not None:
                    print("\n[Planner] A query is already running in background! Please wait for it to finish.")
                else:
                    query_counter += 1
                    # Capture both sideview and top birdview frames immediately
                    side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
                    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                    img_side = Image.fromarray(side_arr)
                    img_top = Image.fromarray(top_arr)
                    eef_pos = env.sim.data.site_xpos[site_id].copy().tolist()
                    gripper_qpos = float(env.sim.data.qpos[5])

                    # Save stitched dual-camera view to disk for user inspection
                    plans_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "interactive_plans"))
                    os.makedirs(plans_dir, exist_ok=True)
                    canvas = Image.new("RGB", (1024, 512))
                    canvas.paste(img_side, (0, 0))
                    canvas.paste(img_top, (512, 0))
                    dual_path = os.path.join(plans_dir, f"plan_{query_counter}_dual.png")
                    canvas.save(dual_path)

                    # Ground target position and calculate alignment error
                    target_xy = controller.cached_target_xy
                    target_yaw = controller.cached_target_yaw
                    if target_xy is None:
                        # Ensure completely unobstructed overhead view by parking arm if needed
                        top_arr_clean = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                        loc = controller.vision.locate_target(top_arr_clean, current_target_color)
                        if loc is None:
                            controller.park()
                            top_arr_clean = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                            loc = controller.vision.locate_target(top_arr_clean, current_target_color)
                        if loc is not None:
                            target_xy = (loc[0], loc[1])
                            target_yaw = loc[2]
                            controller.cached_target_xy = target_xy
                            controller.cached_target_yaw = target_yaw
                            print(f"             [Grounding] Acquired '{current_target_color}' at X={target_xy[0]:.3f}m, Y={target_xy[1]:.3f}m, Yaw={np.degrees(target_yaw):+.1f}°")

                    err_xy_mm = 0.0
                    is_aligned = False
                    if target_xy is not None:
                        err_xy = float(np.linalg.norm(np.array(eef_pos[:2]) - np.array(target_xy)))
                        err_xy_mm = err_xy * 1000.0
                        is_aligned = (err_xy < 0.025) and (abs(eef_pos[2] - controller.ELEVATION_HOVER) < 0.040)

                    instruction_text = format_instruction(current_target_color)
                    print(f"\n[Planner #{query_counter}] Dual-camera snapshot captured (Side + Top View).")
                    print(f"             EEF Z={eef_pos[2]:.3f}m, Gripper={gripper_qpos:.2f} | Saved: {dual_path}")
                    if target_xy is not None:
                        print(f"             Target [{current_target_color}]: X={target_xy[0]:.3f}m, Y={target_xy[1]:.3f}m, Yaw={np.degrees(target_yaw):+.1f}° | Planar Error: {err_xy_mm:.1f}mm (Aligned: {is_aligned})")
                    print(f"             Instruction: '{instruction_text}'")
                    print(f"             Submitting to {args.backend} + {args.decision_backend} in background worker (simulation continues running at 20 FPS)...")

                    def _async_query(side_im, top_im, inst, pos, grip, q_id, t_xy, e_xy, is_al):
                        t0 = time.time()
                        p = planner.query(
                            side_im, top_im, inst, pos, grip,
                            target_xy=t_xy, err_xy_mm=e_xy, is_aligned=is_al
                        )
                        dec_res = _run_decisions(p, pos, grip)
                        return p, dec_res, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query,
                        img_side,
                        img_top,
                        instruction_text,
                        eef_pos,
                        gripper_qpos,
                        query_counter,
                        target_xy,
                        err_xy_mm,
                        is_aligned,
                    )

            # Handle Custom Prompt Trigger ('T')
            if device.check_prompt_trigger():
                if planner is None:
                    print("\n[Planner] Backend is disabled (--backend none).")
                elif active_future is not None:
                    print("\n[Planner] A query is already running in background! Please wait for it to finish.")
                else:
                    # Brief prompt in terminal
                    print("\n[Custom Prompt Triggered] Enter your prompt below (or press Enter for default):")
                    custom_text = input("User Prompt > ").strip()
                    if not custom_text:
                        custom_text = format_instruction(current_target_color)

                    # Dynamically update target color based on instruction
                    low = custom_text.lower()
                    if "pen" in low or "yellow" in low:
                        current_target_color = "yellow"
                        controller.cached_target_xy = None
                    elif "can" in low or "soda" in low or "coke" in low:
                        current_target_color = "soda"
                        controller.cached_target_xy = None
                    elif "green" in low:
                        current_target_color = "green"
                        controller.cached_target_xy = None
                    elif "blue" in low:
                        current_target_color = "blue"
                        controller.cached_target_xy = None
                    elif "red" in low:
                        current_target_color = "red"
                        controller.cached_target_xy = None

                    query_counter += 1
                    side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
                    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                    img_side = Image.fromarray(side_arr)
                    img_top = Image.fromarray(top_arr)
                    eef_pos = env.sim.data.site_xpos[site_id].copy().tolist()
                    gripper_qpos = float(env.sim.data.qpos[5])

                    plans_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "interactive_plans"))
                    os.makedirs(plans_dir, exist_ok=True)
                    canvas = Image.new("RGB", (1024, 512))
                    canvas.paste(img_side, (0, 0))
                    canvas.paste(img_top, (512, 0))
                    dual_path = os.path.join(plans_dir, f"plan_{query_counter}_dual.png")
                    canvas.save(dual_path)

                    target_xy = controller.cached_target_xy
                    target_yaw = controller.cached_target_yaw
                    if target_xy is None:
                        loc = controller.vision.locate_target(top_arr, current_target_color)
                        if loc is not None:
                            target_xy = (loc[0], loc[1])
                            target_yaw = loc[2]
                            controller.cached_target_xy = target_xy
                            controller.cached_target_yaw = target_yaw

                    err_xy_mm = 0.0
                    is_aligned = False
                    if target_xy is not None:
                        err_xy = float(np.linalg.norm(np.array(eef_pos[:2]) - np.array(target_xy)))
                        err_xy_mm = err_xy * 1000.0
                        is_aligned = (err_xy < 0.025) and (abs(eef_pos[2] - controller.ELEVATION_HOVER) < 0.040)

                    print(f"[Planner #{query_counter}] Querying with custom instruction: '{custom_text}'...")

                    def _async_query_custom(side_im, top_im, inst, pos, grip, q_id, t_xy, e_xy, is_al):
                        t0 = time.time()
                        p = planner.query(
                            side_im, top_im, inst, pos, grip,
                            target_xy=t_xy, err_xy_mm=e_xy, is_aligned=is_al
                        )
                        dec_res = _run_decisions(p, pos, grip)
                        return p, dec_res, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query_custom,
                        img_side,
                        img_top,
                        custom_text,
                        eef_pos,
                        gripper_qpos,
                        query_counter,
                        target_xy,
                        err_xy_mm,
                        is_aligned,
                    )

            # Apply 3D viewer mouse perturbations (allows user to drag cubes in 3D window)
            if env.viewer and getattr(env.viewer, "viewer", None):
                v = env.viewer.viewer
                if getattr(v, "perturb", None) and (v.perturb.active or v.perturb.select):
                    import mujoco
                    mujoco.mjv_applyPerturbPose(env.sim.model._model, env.sim.data._data, v.perturb, 0)
                    mujoco.mjv_applyPerturbForce(env.sim.model._model, env.sim.data._data, v.perturb)

            # Re-sample keyboard action to guarantee freshest synchronized angles
            action = device.get_action()

            # Step physics simulation
            obs, reward, done, info = env.step(action)

            # Render onscreen GLFW frame
            env.render()

            # Maintain 20 FPS
            elapsed = time.time() - start_time
            sleep_time = (1.0 / 20.0) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping interactive session...")

    finally:
        device.stop()
        executor.shutdown(wait=False)
        env.close()
        print("Robosuite interactive environment closed cleanly.")


if __name__ == "__main__":
    main()

