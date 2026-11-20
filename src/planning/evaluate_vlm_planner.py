"""
Benchmark evaluator for testing VLM high-level semantic planning on SO-101 manipulation tasks.
Supports both cloud API backends (Google Gemini, OpenRouter) and local Qwen3-VL-8B.
Uses Dual-Camera Perception:
  - Camera View 1: Side Profile View (Elevation Z & Table Clearance)
  - Camera View 2: Top Birdview View (Planar X-Y Centering & Alignment)
"""
import os
import sys
import json
import time
import argparse
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from prompts import PLANNING_SYSTEM_PROMPT, get_planning_user_prompt

SCENES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "test_scenes"))


def extract_json_object(raw_text: str) -> dict:
    """Robustly extract the JSON object from model output with syntax repair and fallback."""
    import re
    cleaned = raw_text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json")[1].split("```")[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```")[1].split("```")[0].strip()

    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1:
        if end_idx != -1 and end_idx > start_idx:
            candidate = cleaned[start_idx : end_idx + 1]
        else:
            candidate = cleaned[start_idx:]
    else:
        candidate = cleaned

    try:
        return json.loads(candidate)
    except Exception:
        pass

    sub = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        return json.loads(sub)
    except Exception:
        pass

    quote_count = sub.count('"') - sub.count(r'\"')
    repaired = sub
    if quote_count % 2 != 0:
        repaired += '"'
    open_braces = repaired.count('{') - repaired.count('}')
    if open_braces > 0:
        repaired += '}' * open_braces
    try:
        return json.loads(repaired)
    except Exception:
        pass

    extracted = {
        "reasoning": {"raw": raw_text[:200]},
        "visual_state": {},
        "current_stage": "INITIAL",
        "next_subgoal_intent": "APPROACH_PRE_GRASP",
        "is_task_complete": False,
    }
    intent_match = re.search(r'"next_subgoal_intent"\s*:\s*"([^"]+)"', raw_text)
    if intent_match:
        extracted["next_subgoal_intent"] = intent_match.group(1).strip()
    else:
        for prim in ["APPROACH_PRE_GRASP", "DESCEND_TO_OBJECT", "GRASP_OBJECT", "LIFT_OBJECT", "HOLD_STABLE", "RECOVERY_REOPEN"]:
            if prim in raw_text:
                extracted["next_subgoal_intent"] = prim
                break
    return extracted


def run_gemini_backend(
    img_side: Image.Image,
    img_top: Image.Image,
    instruction: str,
    api_key: str,
    eef_pos: list = None,
    gripper_qpos: float = None,
    model: str = "gemini-3.5-flash-lite",
):
    """Query Google Gemini API for dual-view high-level semantic planning."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = f"{PLANNING_SYSTEM_PROMPT}\n\n{get_planning_user_prompt(instruction, eef_pos, gripper_qpos)}"

    response = client.models.generate_content(
        model=model,
        contents=[img_side, img_top, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    return json.loads(response.text)


def run_openrouter_backend(img_side: Image.Image, img_top: Image.Image, instruction: str, api_key: str, model_id: str = "qwen/qwen-2.5-vl-72b-instruct:free", eef_pos: list = None, gripper_qpos: float = None):
    """Query OpenRouter API using OpenAI-compatible SDK with dual-image input."""
    import base64
    import io
    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    def to_b64(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    b64_side = to_b64(img_side)
    b64_top = to_b64(img_top)

    user_prompt = f"{PLANNING_SYSTEM_PROMPT}\n\n{get_planning_user_prompt(instruction, eef_pos, gripper_qpos)}"

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Camera View 1 (Side Profile - Vertical Elevation & Clearance):"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_side}"}},
                    {"type": "text", "text": "Camera View 2 (Top Overhead Birdview - Planar X-Y Centering & Alignment):"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_top}"}},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ],
        temperature=0.1,
    )
    raw_content = response.choices[0].message.content.strip()
    return extract_json_object(raw_content)


def run_local_qwen_backend(img_side: Image.Image, img_top: Image.Image, instruction: str, model, processor, eef_pos: list = None, gripper_qpos: float = None):
    """Query local 4-bit Qwen3-VL-8B using dual-camera input."""
    import torch
    from qwen_vl_utils import process_vision_info

    prompt = f"{PLANNING_SYSTEM_PROMPT}\n\n{get_planning_user_prompt(instruction, eef_pos, gripper_qpos)}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Camera View 1 (Side Profile - Vertical Elevation & Clearance):"},
                {"type": "image", "image": img_side},
                {"type": "text", "text": "Camera View 2 (Top Overhead Birdview - Planar X-Y Centering & Alignment):"},
                {"type": "image", "image": img_top},
                {"type": "text", "text": prompt},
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
        generated_ids = model.generate(**inputs, max_new_tokens=400, do_sample=False)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    return extract_json_object(output_text)


def evaluate_benchmark(backend: str = "local_qwen", api_key: str = None, model_id: str = None):
    metadata_file = os.path.join(SCENES_DIR, "scenes_metadata.json")
    if not os.path.exists(metadata_file):
        print(f"Error: Metadata file not found at {metadata_file}. Run capture_test_scenes.py first.", file=sys.stderr)
        return

    with open(metadata_file, "r") as f:
        scenes = json.load(f)

    print("=" * 70)
    print(f"DUAL-VIEW VLM SEMANTIC PLANNING BENCHMARK: SO-101 ROBOT ARM")
    print(f"Cameras: Side View + Top Birdview | Backend: {backend.upper()} | Scenes: {len(scenes)}")
    print("=" * 70)

    # Initialize local model if requested
    local_model, local_processor = None, None
    if backend == "local_qwen":
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelClass

        model_name = model_id or "Qwen/Qwen2.5-VL-3B-Instruct"
        print(f"Loading 4-bit local model: {model_name}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        local_processor = AutoProcessor.from_pretrained(model_name)
        local_model = ModelClass.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            low_cpu_mem_usage=False,
            device_map={"": 0},
            torch_dtype=torch.bfloat16,
        )

    results = []
    correct_subgoals = 0

    for idx, scene in enumerate(scenes):
        side_path = os.path.join(SCENES_DIR, scene["filename"])
        top_path = os.path.join(SCENES_DIR, scene.get("filename_top", scene["filename"].replace(".png", "_top.png")))

        img_side = Image.open(side_path)
        img_top = Image.open(top_path)
        expected = scene["expected_subgoal"]
        stage = scene["stage"]
        eef_pos = scene.get("eef_pos")
        gripper_qpos = scene.get("gripper_qpos")

        print(f"\n[{idx + 1}/{len(scenes)}] Evaluating '{scene['filename']}' (Side + Top) [{stage}]...")

        start_time = time.time()
        try:
            if backend == "gemini":
                plan = run_gemini_backend(img_side, img_top, "Pick up the red cube and lift it up", api_key, eef_pos, gripper_qpos)
            elif backend == "openrouter":
                plan = run_openrouter_backend(img_side, img_top, "Pick up the red cube and lift it up", api_key, model_id=model_id or "qwen/qwen-2.5-vl-72b-instruct:free", eef_pos=eef_pos, gripper_qpos=gripper_qpos)
            elif backend == "local_qwen":
                plan = run_local_qwen_backend(img_side, img_top, "Pick up the red cube and lift it up", local_model, local_processor, eef_pos, gripper_qpos)
            else:
                raise ValueError(f"Unknown backend: {backend}")

            elapsed = time.time() - start_time
            pred_subgoal = plan.get("next_subgoal_intent", "UNKNOWN")
            is_match = (pred_subgoal == expected)
            if is_match:
                correct_subgoals += 1

            status_symbol = "MATCH" if is_match else "MISMATCH"
            print(f"   Status:        [{status_symbol}]")
            print(f"   Expected:      {expected}")
            print(f"   Predicted:     {pred_subgoal}")
            print(f"   Detected Stage: {plan.get('current_stage')}")
            print(f"   Reasoning:     {plan.get('reasoning')}")
            print(f"   Visual State:  {plan.get('visual_state')}")
            print(f"   Latency:       {elapsed:.2f}s")

            results.append({
                "filename": scene["filename"],
                "filename_top": scene.get("filename_top"),
                "stage": stage,
                "expected": expected,
                "predicted": pred_subgoal,
                "is_match": is_match,
                "latency_sec": elapsed,
                "plan": plan,
            })

        except Exception as e:
            print(f"   Error: {e}")
            results.append({
                "filename": scene["filename"],
                "stage": stage,
                "expected": expected,
                "predicted": "ERROR",
                "is_match": False,
                "error": str(e),
            })

    accuracy = (correct_subgoals / len(scenes)) * 100
    avg_latency = sum(r.get("latency_sec", 0) for r in results) / len(results)

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY (DUAL-VIEW)")
    print(f"Total Scenes:        {len(scenes)}")
    print(f"Correct Sub-Goals:   {correct_subgoals}/{len(scenes)}")
    print(f"Planning Accuracy:   {accuracy:.1f}%")
    print(f"Average Latency:     {avg_latency:.2f}s per decision")
    print("=" * 70)

    report_file = os.path.join(SCENES_DIR, f"benchmark_report_dual_{backend}.json")
    with open(report_file, "w") as f:
        json.dump({"summary": {"accuracy": accuracy, "avg_latency": avg_latency}, "details": results}, f, indent=2)
    print(f"Full report saved to {report_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Dual-View VLM semantic planning on SO-101 benchmark.")
    parser.add_argument("--backend", choices=["gemini", "openrouter", "local_qwen"], default="local_qwen")
    parser.add_argument("--api_key", type=str, default=None, help="API key for Gemini or OpenRouter")
    parser.add_argument("--model_id", type=str, default=None, help="Model ID for OpenRouter or HuggingFace local model")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    evaluate_benchmark(backend=args.backend, api_key=api_key, model_id=args.model_id)
