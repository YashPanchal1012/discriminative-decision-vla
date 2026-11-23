"""
colab/vlm_server.py

FastAPI server hosting Qwen/Qwen2.5-VL-7B-Instruct on an NVIDIA L4 GPU.
Designed for execution on Google Colab Pro instances via google-colab-cli.

Endpoints:
- GET  /health   -> GPU memory allocation and model loading status
- POST /ground   -> Zero-shot visual grounding from raw 512x512 overhead frames
- POST /plan     -> Multimodal System 2 reasoning over dual camera streams

Automated Cloudflare Tunnel:
When started with --tunnel, launches cloudflared and writes the public HTTPS URL
to /content/vlm_endpoint.txt.
"""

import os
import sys
import json
import re
import time
import base64
import io
import argparse
import subprocess
import threading
from typing import Optional, Dict, Any, List

import torch
from pydantic import BaseModel
from PIL import Image

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info

# Initialize FastAPI
app = FastAPI(title="SO-101 VLA Qwen3-VL-8B Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
model = None
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    global model, processor
    print(f"[VLM Server] Initializing model: {MODEL_ID} on device: {device}...")
    t0 = time.time()
    
    # Load processor with max pixels configured for 512x512 low-latency
    min_pixels = 256 * 28 * 28
    max_pixels = 512 * 512
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    
    # Load model in bfloat16 for optimal L4 Tensor Core utilization
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        print(f"[VLM Server] AutoModelForImageTextToText fallback ({e}), attempting AutoModelForCausalLM...")
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
    
    elapsed = time.time() - t0
    allocated_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[VLM Server] Model loaded successfully in {elapsed:.2f}s! GPU VRAM allocated: {allocated_gb:.2f} GB")


class GroundRequest(BaseModel):
    image_base64: str
    target_description: str
    temperature: float = 0.1
    max_new_tokens: int = 256


class PlanRequest(BaseModel):
    overhead_image_base64: str
    side_image_base64: str
    task_instruction: str
    telemetry: Optional[Dict[str, Any]] = None
    temperature: float = 0.2
    max_new_tokens: int = 512


def decode_base64_image(b64_str: str) -> Image.Image:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


@app.get("/health")
def health():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "device_name": torch.cuda.get_device_name(0),
            "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024**3), 3),
            "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024**3), 3),
            "total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 3),
        }
    return {
        "status": "ready" if model is not None else "loading",
        "model_id": MODEL_ID,
        "device": device,
        "gpu": gpu_info,
    }


@app.post("/ground")
def ground_target(req: GroundRequest):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is still initializing")

    t0 = time.time()
    try:
        image = decode_base64_image(req.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64: {e}")

    prompt = (
        f"You are a robot vision perception module operating on a tabletop workspace.\n"
        f"Target object to locate: \"{req.target_description}\".\n"
        f"Detect the target object on the table and return its 2D bounding box normalized to [0, 1000] "
        f"where [0, 0] is top-left and [1000, 1000] is bottom-right [ymin, xmin, ymax, xmax].\n"
        f"If the object is elongated, estimate its orientation yaw angle in degrees (-90 to +90).\n"
        f"Output strictly valid JSON with this exact schema:\n"
        f"```json\n"
        f"{{\n"
        f"  \"target\": \"{req.target_description}\",\n"
        f"  \"box_2d_1000\": [ymin, xmin, ymax, xmax],\n"
        f"  \"confidence\": 0.95,\n"
        f"  \"orientation_yaw_deg\": 0.0\n"
        f"}}\n"
        f"```"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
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
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=False if req.temperature < 0.01 else True,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    # Parse JSON output
    data = None
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", output_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
        except Exception:
            pass

    if not data:
        brace_match = re.search(r"(\{.*\})", output_text, re.DOTALL)
        if brace_match:
            try:
                data = json.loads(brace_match.group(1))
            except Exception:
                pass

    if not data or "box_2d_1000" not in data:
        # Fallback coordinate regex: looks for 4 numbers
        nums = re.findall(r"\b\d{1,4}\b", output_text)
        if len(nums) >= 4:
            box = [int(nums[0]), int(nums[1]), int(nums[2]), int(nums[3])]
            data = {
                "target": req.target_description,
                "box_2d_1000": box,
                "confidence": 0.70,
                "orientation_yaw_deg": 0.0,
            }
        else:
            return {
                "success": False,
                "error": "Failed to extract bounding box from model output",
                "raw_output": output_text,
                "inference_time_ms": round((time.time() - t0) * 1000, 2),
            }

    box = data.get("box_2d_1000", [0, 0, 0, 0])
    conf = float(data.get("confidence", 0.85))
    yaw = float(data.get("orientation_yaw_deg", 0.0))

    return {
        "success": True,
        "target": req.target_description,
        "box_2d_1000": box,
        "confidence": conf,
        "orientation_yaw_deg": yaw,
        "raw_output": output_text,
        "inference_time_ms": round((time.time() - t0) * 1000, 2),
    }


@app.post("/plan")
def plan_system2(req: PlanRequest):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is still initializing")

    t0 = time.time()
    try:
        img_top = decode_base64_image(req.overhead_image_base64)
        img_side = decode_base64_image(req.side_image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image input: {e}")

    telemetry_str = json.dumps(req.telemetry or {}, indent=2)
    prompt = (
        f"You are System 2 in a decoupled Vision-Language-Action robot manipulation pipeline.\n"
        f"Task Instruction: \"{req.task_instruction}\"\n"
        f"Current Robot Telemetry:\n{telemetry_str}\n\n"
        f"Analyze Image 1 (Overhead Birdview) and Image 2 (Side-Angle View).\n"
        f"Evaluate end-effector elevation, planar centering, and object state.\n"
        f"Output strictly valid JSON with this schema:\n"
        f"```json\n"
        f"{{\n"
        f"  \"reasoning\": \"Chain-of-thought analysis of clearances and task stage\",\n"
        f"  \"current_stage\": \"INITIAL | APPROACHING | DESCENDING | GRASPING | LIFTING | COMPLETED\",\n"
        f"  \"next_subgoal_intent\": \"APPROACH_PRE_GRASP | DESCEND_TO_OBJECT | GRASP_OBJECT | LIFT_OBJECT | HOLD_STABLE | RECOVERY_REOPEN\",\n"
        f"  \"is_task_complete\": false,\n"
        f"  \"eef_elevation_z\": 0.960,\n"
        f"  \"gripper_aperture\": 1.745,\n"
        f"  \"planar_error_mm\": 1.8,\n"
        f"  \"serialized_record\": \"=== ROBOT & SCENE PERCEPTION RECORD ===\\n...\"\n"
        f"}}\n"
        f"```"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_top},
                {"type": "image", "image": img_side},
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
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=False if req.temperature < 0.01 else True,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    plan_data = None
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", output_text, re.DOTALL)
    if json_match:
        try:
            plan_data = json.loads(json_match.group(1))
        except Exception:
            pass

    if not plan_data:
        brace_match = re.search(r"(\{.*\})", output_text, re.DOTALL)
        if brace_match:
            try:
                plan_data = json.loads(brace_match.group(1))
            except Exception:
                pass

    if plan_data:
        if "next_subgoal_intent" not in plan_data and "proposed_subgoal" in plan_data:
            plan_data["next_subgoal_intent"] = plan_data["proposed_subgoal"]
        if "proposed_subgoal" not in plan_data and "next_subgoal_intent" in plan_data:
            plan_data["proposed_subgoal"] = plan_data["next_subgoal_intent"]
        if "current_stage" not in plan_data and "manipulation_stage" in plan_data:
            plan_data["current_stage"] = plan_data["manipulation_stage"]
        if "is_task_complete" not in plan_data:
            plan_data["is_task_complete"] = False

    return {
        "success": True if plan_data else False,
        "plan": plan_data,
        "raw_output": output_text,
        "inference_time_ms": round((time.time() - t0) * 1000, 2),
    }


def run_tunnel(port: int = 8000, endpoint_file: str = "/content/vlm_endpoint.txt"):
    """Spawns cloudflared in a background thread and extracts the public tunnel URL."""
    time.sleep(2.0)
    print(f"[Tunnel] Starting cloudflared tunnel on port {port}...")
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in iter(proc.stdout.readline, ""):
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if match:
                url = match.group(0)
                print("\n" + "=" * 60)
                print(f"[TUNNEL ACTIVE] Public Colab VLM Endpoint: {url}")
                print("=" * 60 + "\n")
                with open(endpoint_file, "w") as f:
                    f.write(url.strip())
                break
    except Exception as e:
        print(f"[Tunnel Error] Failed to launch cloudflared: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--tunnel", action="store_true", help="Launch Cloudflare HTTPS tunnel")
    parser.add_argument("--endpoint-file", type=str, default="/content/vlm_endpoint.txt")
    args = parser.parse_args()

    # Load weights prior to starting server
    load_model()

    if args.tunnel:
        t = threading.Thread(target=run_tunnel, args=(args.port, args.endpoint_file), daemon=True)
        t.start()

    print(f"[VLM Server] Starting Uvicorn on {args.host}:{args.port}...")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
