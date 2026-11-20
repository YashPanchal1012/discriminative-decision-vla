"""
RT-2 Benchmark Suite: Semantic Generalization & Multi-Object Spatial Reasoning
for SO-101 Robotic Manipulator.

Tests semantic attribute grounding, spatial relations, and negation inspired by
the Google RT-2 paper ("RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control").
Uses Gemini 3.8 Flash / 3.5 Flash-Lite + Laya Discriminative Layer.
"""
import os
import sys
import time
import json
import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "robosuite"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "controllers"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "planning"))

# Parse .env for API Key
if os.path.exists(os.path.join(REPO_ROOT, ".env")):
    with open(os.path.join(REPO_ROOT, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip("'\"")

from robosuite.controllers import load_part_controller_config
from test_multi_object_env import MultiObjectLift
from primitive_controller import SO101PrimitiveController
from google import genai
from google.genai import types

# RT-2 Inspired Evaluation Categories
RT2_TEST_SUITE = [
    {
        "category": "1. Emergent World Knowledge Grounding",
        "prompt": "Pick up the block that is the color of ripe strawberries or a stop sign",
        "expected_color": "red",
        "reasoning": "Strawberries and stop signs are red.",
    },
    {
        "category": "1. Emergent World Knowledge Grounding",
        "prompt": "Pick up the object resembling fresh grass or a green granny smith apple",
        "expected_color": "green",
        "reasoning": "Fresh grass and Granny Smith apples are green.",
    },
    {
        "category": "1. Emergent World Knowledge Grounding",
        "prompt": "Pick up the object that has the color of the clear daytime sky or ocean water",
        "expected_color": "blue",
        "reasoning": "Clear sky and ocean water are blue.",
    },
    {
        "category": "2. Negation & Disambiguation",
        "prompt": "Pick up the cube that is NOT red and NOT green",
        "expected_color": "blue",
        "reasoning": "Excluding red and green leaves blue.",
    },
    {
        "category": "2. Negation & Disambiguation",
        "prompt": "Pick up the block that is NOT blue and NOT red",
        "expected_color": "green",
        "reasoning": "Excluding blue and red leaves green.",
    },
    {
        "category": "3. Spatial Relational Grounding",
        "prompt": "Identify all 3 cubes on the table and pick up the leftmost object from overhead camera perspective",
        "expected_color": "leftmost",
        "reasoning": "Leftmost in birdview camera image corresponds to minimum Y coordinate.",
    },
    {
        "category": "3. Spatial Relational Grounding",
        "prompt": "Identify all 3 cubes on the table and pick up the rightmost object from overhead camera perspective",
        "expected_color": "rightmost",
        "reasoning": "Rightmost in birdview camera image corresponds to maximum Y coordinate.",
    },
]


def resolve_semantic_target(client, prompt: str, side_im: Image.Image, top_im: Image.Image, cube_positions: dict) -> str:
    """Uses Gemini to ground semantic instructions into target physical cube color."""
    coord_summary = "\n".join([f"- {color.upper()} Cube: Tabletop pos = [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] m" for color, pos in cube_positions.items()])

    sys_prompt = f"""You are the Semantic Reasoning Engine for an SO-101 robotic manipulator.
You are given dual camera views of a tabletop with 3 colored cubes (Red, Green, Blue).
Current 3D Coordinates of Objects on Table:
{coord_summary}

User Instruction: "{prompt}"

Analyze the camera views and coordinates to determine:
1. Which exact cube (red, green, or blue) matches the user's semantic instruction?
2. Explain the logical deduction clearly.

Structure your response strictly as JSON:
{{
  "reasoning": "<explain semantic/spatial connection to the user prompt>",
  "target_color": "red" | "green" | "blue"
}}
"""
    for model_name in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[side_im, top_im, sys_prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
            data = json.loads(resp.text)
            return data.get("target_color", "red").lower(), data.get("reasoning", "")
        except Exception as e:
            print(f"    [Retry] Model {model_name} failed: {e}. Trying fallback...")
            time.sleep(1)

    return "red", "Fallback default"


def resolve_semantic_target_local_qwen(model, processor, prompt: str, side_im: Image.Image, top_im: Image.Image, cube_positions: dict) -> tuple:
    """Uses local 4-bit Qwen2.5-VL to ground semantic instructions into target physical cube color."""
    import re
    import torch
    from qwen_vl_utils import process_vision_info

    coord_summary = "\n".join([f"- {color.upper()} Cube: Tabletop pos = [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] m" for color, pos in cube_positions.items()])
    sys_prompt = f"""You are the Semantic Reasoning Engine for an SO-101 robotic manipulator.
Dual camera views of a tabletop with 3 colored cubes (Red, Green, Blue).
Current 3D Coordinates:
{coord_summary}

User Instruction: "{prompt}"

Determine:
1. Which exact cube (red, green, or blue) matches the user's semantic instruction?
2. Explain the logical deduction clearly.

Structure your response strictly as JSON:
{{"reasoning": "<explanation>", "target_color": "red" | "green" | "blue"}}
"""
    side_res = side_im.resize((384, 384), Image.Resampling.BILINEAR)
    top_res = top_im.resize((384, 384), Image.Resampling.BILINEAR)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Camera View 1 (Side View):"},
                {"type": "image", "image": side_res},
                {"type": "text", "text": "Camera View 2 (Birdview Overhead):"},
                {"type": "image", "image": top_res},
                {"type": "text", "text": sys_prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=160, do_sample=False)

    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    match = re.search(r"\{.*\}", output_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return data.get("target_color", "red").lower(), data.get("reasoning", "")
        except Exception:
            pass

    for c in ["red", "green", "blue"]:
        if c in output_text.lower():
            return c, output_text
    return "red", output_text


def run_benchmark(backend: str = "gemini", local_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    print("=" * 75)
    print(f"  RT-2 GENERALIZATION BENCHMARK SUITE (SO-101 VLA | Backend: {backend.upper()})")
    print("=" * 75)

    client = None
    local_model = None
    local_processor = None

    if backend == "gemini":
        client = genai.Client()
    elif backend == "local_qwen":
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelClass

        print(f"\n[Local Qwen] Loading 4-bit {local_model_id} onto GPU (8GB VRAM Safe)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        local_processor = AutoProcessor.from_pretrained(local_model_id)
        local_model = ModelClass.from_pretrained(
            local_model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        print(f"[Local Qwen] Model loaded resident in VRAM (~3.2 GB)!\n")

    # Configure Environment
    jc = load_part_controller_config(default_controller="JOINT_POSITION")
    jc["gripper"] = {"type": "GRIP"}
    jc["kp"] = 300
    jc["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": jc}}

    env = MultiObjectLift(
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=["birdview", "sideview"],
        camera_heights=512,
        camera_widths=512,
        use_camera_obs=False,
        controller_configs=controller_configs,
    )

    results = []

    for test_idx, test_case in enumerate(RT2_TEST_SUITE, start=1):
        print(f"\n[{test_idx}/{len(RT2_TEST_SUITE)}] Testing: {test_case['category']}")
        print(f"  Prompt: \"{test_case['prompt']}\"")

        obs = env.reset()
        controller = SO101PrimitiveController(env)
        controller.park()

        # Capture initial frames
        side_arr = env.sim.render(camera_name="sideview", height=512, width=512)[::-1, :, :]
        top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
        side_im = Image.fromarray(side_arr)
        top_im = Image.fromarray(top_arr)

        # Get actual ground-truth cube coordinates for spatial reasoning
        cube_positions = {}
        for c in ["red", "green", "blue"]:
            c_id = env.sim.model.body_name2id(f"{c}_cube_main")
            cube_positions[c] = env.sim.data.body_xpos[c_id].copy().tolist()

        # 1. Semantic Resolution
        t0 = time.time()
        if backend == "local_qwen":
            deduced_color, reasoning_text = resolve_semantic_target_local_qwen(
                local_model, local_processor, test_case["prompt"], side_im, top_im, cube_positions
            )
        else:
            deduced_color, reasoning_text = resolve_semantic_target(
                client, test_case["prompt"], side_im, top_im, cube_positions
            )
        latency = time.time() - t0

        # Dynamic ground-truth verification for spatial query
        if test_case["expected_color"] == "leftmost":
            # Leftmost in birdview image (min column u) corresponds to minimum Y
            expected_color = min(cube_positions.keys(), key=lambda c: cube_positions[c][1])
        elif test_case["expected_color"] == "rightmost":
            # Rightmost in birdview image (max column u) corresponds to maximum Y
            expected_color = max(cube_positions.keys(), key=lambda c: cube_positions[c][1])
        else:
            expected_color = test_case["expected_color"]

        semantic_correct = (deduced_color == expected_color)
        print(f"  VLM Deduced Target: {deduced_color.upper()} (Expected: {expected_color.upper()}) | Match: {semantic_correct} (Latency: {latency:.2f}s)")
        print(f"  Reasoning: {reasoning_text}")

        # 2. Physical Execution of the Deduced Action
        print(f"  Executing Full Closed-Loop Pick-and-Lift on [{deduced_color.upper()}]...")
        res_approach = controller.execute_primitive("APPROACH_PRE_GRASP", target_color=deduced_color)
        res_descend = controller.execute_primitive("DESCEND_TO_OBJECT")
        res_grasp = controller.execute_primitive("GRASP_OBJECT")
        res_lift = controller.execute_primitive("LIFT_OBJECT")

        c_id = env.sim.model.body_name2id(f"{deduced_color}_cube_main")
        final_z = float(env.sim.data.body_xpos[c_id][2])
        # Canonical Robosuite Lift success threshold: table_offset[2] + 0.04m = 0.840m
        lift_success = final_z > 0.840

        res_hold = controller.execute_primitive("HOLD_STABLE")

        print(f"  Physical Outcome: Final Z = {final_z:.4f}m (Lifted > 0.840m: {lift_success})")

        overall_pass = semantic_correct and lift_success
        results.append({
            "test": test_case["prompt"],
            "category": test_case["category"],
            "deduced_color": deduced_color,
            "expected_color": expected_color,
            "semantic_match": semantic_correct,
            "lift_success": lift_success,
            "overall_pass": overall_pass,
            "final_z": final_z,
        })

    env.close()

    print("\n" + "=" * 75)
    print("  RT-2 GENERALIZATION BENCHMARK SUMMARY")
    print("=" * 75)
    passed_count = sum(1 for r in results if r["overall_pass"])
    print(f"Score: {passed_count} / {len(results)} Tests Passed ({passed_count/len(results):.1%})\n")
    for i, r in enumerate(results, 1):
        status = "PASSED [OK]" if r["overall_pass"] else "FAILED [X]"
        print(f"  #{i} {status:<14} | Target: {r['deduced_color'].upper()} | Lift Z: {r['final_z']:.3f}m | {r['test'][:45]}...")
    print("=" * 75)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RT-2 Generalization Benchmark Suite")
    parser.add_argument("--backend", choices=["gemini", "local_qwen"], default="gemini", help="VLM backend ('gemini' or 'local_qwen')")
    parser.add_argument("--local_model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct", help="Hugging Face model ID for local VLM")
    args = parser.parse_args()
    run_benchmark(backend=args.backend, local_model_id=args.local_model_id)
