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
from typing import Optional
import numpy as np
from PIL import Image
from pynput.keyboard import Key, Listener

# Robosuite imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "robosuite")))
import robosuite as suite
from robosuite.controllers import load_part_controller_config

PLANNING_SYSTEM_PROMPT = """You are the High-Level Semantic Planner in a hierarchical Vision-Language-Action (VLA) robotic system controlling an SO-101 6-DOF robotic arm in a simulated manipulation environment.

You are provided with TWO complementary synchronized camera views:
- Camera View 1 (Side Profile): Clearly shows vertical elevation Z, table contact (table surface Z=0.80m), and lifting height.
- Camera View 2 (Top Overhead Birdview): Clearly shows horizontal X-Y table alignment, planar reach, and whether the gripper jaws are centered around the red cube.

Environment Reference Coordinates:
- Table surface elevation: Z ~ 0.80 m
- Red cube size: 4cm x 4cm x 4cm
- Gripper jaw states:
  * OPEN: aperture ~ 0.60 (wide open for approaching/surrounding object)
  * CLAMPED: aperture ~ 0.20 (firm contact holding the 4cm cube)
  * CLOSED: aperture <= 0.05 (jaws pressed together empty or closed)

Decision Criteria for Sub-Goal Primitives:
1. "APPROACH_PRE_GRASP": Arm is in initial ready pose (retracted/high, EEF Z > 1.0m). Gripper is not yet positioned over the cube. Needs to move directly above the cube.
2. "DESCEND_TO_OBJECT": Gripper is hovering directly above the cube (EEF Z ~ 0.95m - 1.00m) with open jaws aligned in top view. Needs to descend vertically to surround the cube.
3. "GRASP_OBJECT": Gripper is lowered to table level (EEF Z ~ 0.83m) with open jaws flanking both sides of the cube. Needs to actuate jaws to grasp.
4. "LIFT_OBJECT": Gripper jaws are clamped on the cube (gripper ~ 0.20) at table level (Z ~ 0.83m). Needs to elevate the arm vertically.
5. "HOLD_STABLE": Gripper is elevated high (EEF Z > 0.95m) holding the cube aloft in mid-air. Task successfully completed.
6. "RECOVERY_REOPEN": Gripper closed empty in the air, or grasp missed while cube remains on the table. Needs to reopen gripper and re-align.

You MUST structure your response strictly as valid JSON with "reasoning" FIRST:
{
  "reasoning": {
    "side_view_elevation": "<Analyze elevation Z and vertical progress from Camera View 1>",
    "top_view_alignment": "<Analyze X-Y centering and jaw alignment from Camera View 2>",
    "gripper_status": "<Analyze jaw aperture: open (0.60), clamped on cube (0.20), or closed empty (0.0)>",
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
    raw_text = raw_text.strip()
    if "```json" in raw_text:
        raw_text = raw_text.split("```json")[1].split("```")[0].strip()
    elif "```" in raw_text:
        raw_text = raw_text.split("```")[1].split("```")[0].strip()
    start_idx = raw_text.find("{")
    end_idx = raw_text.rfind("}")
    if start_idx != -1 and end_idx != -1:
        raw_text = raw_text[start_idx : end_idx + 1]
    return json.loads(raw_text)


class SO101InteractiveKeyboard:
    """Teleoperation keyboard listener with Planner trigger keys ('P' and 'T')."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self._pressed_keys = set()
        self._reset_requested = False
        self._plan_requested = False
        self._custom_prompt_requested = False
        self.gripper_closed = False

        self.listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()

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
        elif norm_key in ("num_0", "g") or key == Key.space:
            self.gripper_closed = not self.gripper_closed
        else:
            self._pressed_keys.add(norm_key)

    def _on_release(self, key):
        norm_key = self._normalize_key(key)
        self._pressed_keys.discard(norm_key)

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

    def reset_state(self):
        self._reset_requested = False
        self._pressed_keys.clear()

    def get_action(self) -> Optional[np.ndarray]:
        if self._reset_requested:
            self._reset_requested = False
            return None

        # J1: Shoulder pan (Numpad 4/6 or Left/Right Arrow)
        dj1 = 0.0
        if Key.left in self._pressed_keys or "num_4" in self._pressed_keys:
            dj1 += self.speed
        if Key.right in self._pressed_keys or "num_6" in self._pressed_keys:
            dj1 -= self.speed

        # J2: Shoulder lift (Numpad 8/2 or Up/Down Arrow)
        dj2 = 0.0
        if Key.up in self._pressed_keys or "num_8" in self._pressed_keys:
            dj2 -= self.speed
        if Key.down in self._pressed_keys or "num_2" in self._pressed_keys:
            dj2 += self.speed

        # J3: Elbow flex (Numpad 7/1 or A/D)
        dj3 = 0.0
        if "a" in self._pressed_keys or "num_7" in self._pressed_keys:
            dj3 -= self.speed
        if "d" in self._pressed_keys or "num_1" in self._pressed_keys:
            dj3 += self.speed

        # J4: Wrist flex (Numpad 9/3 or W/S)
        dj4 = 0.0
        if "w" in self._pressed_keys or "num_9" in self._pressed_keys:
            dj4 -= self.speed
        if "s" in self._pressed_keys or "num_3" in self._pressed_keys:
            dj4 += self.speed

        # J5: Wrist roll (Numpad -/+ or / / * or E/R)
        dj5 = 0.0
        if "e" in self._pressed_keys or "num_div" in self._pressed_keys or "num_sub" in self._pressed_keys:
            dj5 -= self.speed
        if "r" in self._pressed_keys or "num_mul" in self._pressed_keys or "num_add" in self._pressed_keys:
            dj5 += self.speed

        gripper_action = 1.0 if self.gripper_closed else -1.0
        return np.array([dj1, dj2, dj3, dj4, dj5, gripper_action])

    def stop(self):
        self.listener.stop()


class VLMPlannerEngine:
    """Wrapper managing in-memory 4-bit Qwen3-VL-8B model inference."""

    def __init__(self, backend: str = "local_qwen", api_key: str = None):
        self.backend = backend
        self.model = None
        self.processor = None
        self.api_key = api_key
        self._init_model()

    def _init_model(self):
        if self.backend == "local_qwen":
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

            model_name = "Qwen/Qwen3-VL-8B-Instruct"
            print("\n" + "=" * 65)
            print(f"[Planner Init] Loading 4-bit {model_name} onto GPU...")
            print("=" * 65)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                low_cpu_mem_usage=False,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
            )
            print("[Planner Init] Qwen3-VL-8B initialized and resident in VRAM (~5.95 GB)!")
        elif self.backend == "gemini":
            print(f"[Planner Init] Connected to Google Gemini API (gemini-2.0-flash).")

    def query(self, img_side: Image.Image, img_top: Image.Image, instruction: str, eef_pos: list, gripper_qpos: float) -> dict:
        state_str = "OPEN" if gripper_qpos > 0.4 else ("CLAMPED ON CUBE" if gripper_qpos > 0.1 else "CLOSED EMPTY")
        user_prompt = (
            f"User Instruction: {instruction}\n"
            f"Current Robot Proprioceptive Telemetry:\n"
            f"- End-Effector Position (X, Y, Z): [{eef_pos[0]:.3f}, {eef_pos[1]:.3f}, {eef_pos[2]:.3f}] m (Table surface Z=0.80m)\n"
            f"- Gripper Joint Position: {gripper_qpos:.2f} ({state_str})\n"
            f"Analyze both camera views and telemetry, perform step-by-step reasoning in JSON, and output the next sub-goal intent."
        )

        full_prompt = f"{PLANNING_SYSTEM_PROMPT}\n\n{user_prompt}"

        if self.backend == "local_qwen":
            import torch
            from qwen_vl_utils import process_vision_info

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Camera View 1 (Side Profile - Vertical Elevation & Clearance):"},
                        {"type": "image", "image": img_side},
                        {"type": "text", "text": "Camera View 2 (Top Overhead Birdview - Planar X-Y Centering & Alignment):"},
                        {"type": "image", "image": img_top},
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
                generated_ids = self.model.generate(**inputs, max_new_tokens=400, do_sample=False)

            trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
            return extract_json(output_text)

        elif self.backend == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[img_side, img_top, full_prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
            return json.loads(response.text)

        return {}


def print_plan_banner(plan: dict, elapsed: float, query_id: int):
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
    print(f"  Next Sub-Goal Intent: >>> {plan.get('next_subgoal_intent')} <<<")
    print(f"  Task Complete:        {plan.get('is_task_complete')}")
    print("=" * 70 + "\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Live Robosuite session with real-time VLM planner.")
    parser.add_argument("--backend", choices=["local_qwen", "gemini", "none"], default="local_qwen")
    parser.add_argument("--api_key", type=str, default=None)
    args = parser.parse_args()

    # 1. Initialize Controller
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 150
    joint_config["output_max"] = 0.08
    joint_config["output_min"] = -0.08
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    # 2. Make Robosuite Environment
    print("[Robosuite] Launching Lift simulation with SO-101 arm (Dual Camera: Side + Top View)...")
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

    # 3. Initialize Planner Engine
    planner = None
    executor = ThreadPoolExecutor(max_workers=1)
    query_counter = 0
    active_future = None

    if args.backend != "none":
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        planner = VLMPlannerEngine(backend=args.backend, api_key=api_key)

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
    print("\nSTANDARD CONTROLS (Use with terminal focused):")
    print("  - Joint 1: Left / Right Arrow | Joint 2: Up / Down Arrow")
    print("  - Joint 3: A / D              | Joint 4: W / S")
    print("  - Joint 5: E / R              | Gripper: Spacebar / G")
    print("  - Trigger Plan: P             | Custom Prompt: T")
    print("  - Reset Scene: Q")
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

            # Check if previous background VLM query completed
            if active_future is not None and active_future.done():
                try:
                    plan, elapsed, q_id = active_future.result()
                    print_plan_banner(plan, elapsed, q_id)
                except Exception as e:
                    print(f"\n[Planner Error] Query failed: {e}")
                active_future = None

            # Handle Plan Trigger ('P' or Numpad 5)
            if device.check_plan_trigger():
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

                    print(f"\n[Planner #{query_counter}] Dual-camera snapshot captured (Side + Top View).")
                    print(f"             EEF Z={eef_pos[2]:.3f}m, Gripper={gripper_qpos:.2f} | Saved: {dual_path}")
                    print(f"             Submitting to {args.backend} in background worker (simulation continues running at 20 FPS)...")

                    def _async_query(side_im, top_im, inst, pos, grip, q_id):
                        t0 = time.time()
                        p = planner.query(side_im, top_im, inst, pos, grip)
                        return p, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query,
                        img_side,
                        img_top,
                        "Pick up the red cube and lift it up",
                        eef_pos,
                        gripper_qpos,
                        query_counter,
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
                        custom_text = "Pick up the red cube and lift it up"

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

                    print(f"[Planner #{query_counter}] Querying with custom instruction: '{custom_text}'...")

                    def _async_query_custom(side_im, top_im, inst, pos, grip, q_id):
                        t0 = time.time()
                        p = planner.query(side_im, top_im, inst, pos, grip)
                        return p, time.time() - t0, q_id

                    active_future = executor.submit(
                        _async_query_custom,
                        img_side,
                        img_top,
                        custom_text,
                        eef_pos,
                        gripper_qpos,
                        query_counter,
                    )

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

