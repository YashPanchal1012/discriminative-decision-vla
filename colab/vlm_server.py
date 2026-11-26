"""
colab/vlm_server.py

FastAPI server hosting a VLM (VLM_MODEL_ID, default Qwen/Qwen3-VL-8B-Instruct) on a Colab GPU,
plus SAM 2 (SAM2_MODEL_ID, default facebook/sam2.1-hiera-large; "none" disables it) for masks.
Designed for execution on Google Colab Pro instances via google-colab-cli.

Model families (picked from VLM_MODEL_ID):
- qwen:  Qwen2.5-VL, Qwen3-VL and fine-tunes of them such as nvidia/Cosmos-Reason2-8B. Grounding asks
         for a bbox_2d box.
- molmo: allenai/Molmo2-* (trust_remote_code, transformers 4.57.1, see run_server.sh). Molmo points
         rather than boxes, so /ground turns its point into a SAM 2 mask and returns the mask's box.
Gated models (Cosmos) need HF_TOKEN in the environment; launch_vlm.py passes it from the local .env.

Endpoints:
- GET  /health   -> GPU memory allocation and model loading status
- POST /ground   -> Open-vocabulary grounding: a box (Qwen bbox_2d, or a Molmo point grown by SAM 2) + SAM 2 mask
- POST /generate -> Generic images + prompt -> text (used for scene perception and task planning)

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

# Initialize FastAPI
app = FastAPI(title="SO-101 VLA Qwen VLM Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
MODEL_FAMILY = "molmo" if "molmo" in MODEL_ID.lower() else "qwen"
SAM2_MODEL_ID = os.environ.get("SAM2_MODEL_ID", "facebook/sam2.1-hiera-large")
# Qwen2.5-VL was trained to output absolute pixels of its resized input; Qwen3-VL outputs 0..1000.
BOX_COORDS = os.environ.get("VLM_BOX_COORDS") or ("absolute" if "qwen2.5" in MODEL_ID.lower() else "relative")
model = None
processor = None
sam_model = None
sam_processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    global model, processor
    print(f"[VLM Server] Initializing model: {MODEL_ID} ({MODEL_FAMILY} family) on device: {device}...")
    t0 = time.time()

    if MODEL_FAMILY == "molmo":
        # Molmo ships its own modelling code and image cropping; the Qwen pixel limits do not apply.
        # Its weights are stored in float32 (~20 GB for the 4B), so load in bfloat16 to fit an L4 next to SAM 2.
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        ).eval()
        allocated_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"[VLM Server] Model loaded in {time.time() - t0:.2f}s! GPU VRAM allocated: {allocated_gb:.2f} GB")
        return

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


def load_sam():
    """Loads SAM 2 for box-prompted masks. On failure /ground still returns boxes (the client then
    segments locally), so a SAM problem never takes the VLM down."""
    global sam_model, sam_processor
    if SAM2_MODEL_ID.lower() == "none":
        print("[VLM Server] SAM 2 disabled (SAM2_MODEL_ID=none).")
        return
    try:
        from transformers import Sam2Model, Sam2Processor
        t0 = time.time()
        sam_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
        sam_model = Sam2Model.from_pretrained(SAM2_MODEL_ID).to(device).eval()
        print(f"[VLM Server] SAM 2 loaded: {SAM2_MODEL_ID} in {time.time() - t0:.2f}s")
    except Exception as e:
        sam_model = sam_processor = None
        print(f"[VLM Server] SAM 2 unavailable ({e}); /ground will return boxes without masks.")


class GroundRequest(BaseModel):
    image_base64: str
    target_description: str
    segment: bool = True          # also return a SAM 2 mask for the box
    temperature: float = 0.0
    max_new_tokens: int = 256


class GenerateRequest(BaseModel):
    images_base64: List[str]
    prompt: str
    image_labels: List[str] = []   # optional caption placed before each image
    temperature: float = 0.0
    max_new_tokens: int = 768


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
        "model_family": MODEL_FAMILY,
        "box_coords": BOX_COORDS if MODEL_FAMILY == "qwen" else "point_1000",
        "sam_model_id": SAM2_MODEL_ID if sam_model is not None else None,
        "device": device,
        "gpu": gpu_info,
    }


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drops a <think>...</think> block (Cosmos-Reason2 writes one when asked to reason) so callers parse
    only the answer. An unterminated block means the reasoning ran out of tokens: keep the text as is."""
    return THINK_RE.sub("", text).strip()


def run_vlm(messages: List[Dict[str, Any]], max_new_tokens: int, temperature: float):
    """Runs one chat turn through the VLM. Returns (output_text, processor_inputs)."""
    gen_kwargs = {"max_new_tokens": max_new_tokens}
    if temperature >= 0.01:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)

    if MODEL_FAMILY == "molmo":
        # Molmo's processor takes PIL images straight from the chat messages and tokenizes in one call
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            generated_ids = model.generate(**inputs, **gen_kwargs)
        new_tokens = generated_ids[0, inputs["input_ids"].size(1):]
        return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), inputs

    from qwen_vl_utils import process_vision_info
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
        generated_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return output_text, inputs


def parse_qwen_boxes(text: str) -> List[Dict[str, Any]]:
    """Extracts [{"bbox_2d": [x1, y1, x2, y2], "label": ...}, ...] from Qwen output (fenced or bare,
    list or single object). Returns [] when the model reports nothing or the output is unparseable."""
    candidates = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL) + [text]
    for chunk in candidates:
        match = re.search(r"(\[.*\]|\{.*\})", chunk, re.DOTALL)
        if not match:
            continue
        try:
            data = json.loads(match.group(1))
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        boxes = []
        for item in items:
            if isinstance(item, dict):
                box = item.get("bbox_2d") or item.get("bbox")
                if isinstance(box, list) and len(box) == 4:
                    boxes.append({"bbox_2d": [float(b) for b in box], "label": str(item.get("label", ""))})
        return boxes
    return []


def box_to_pixels(box: List[float], image_size, inputs) -> List[float]:
    """Converts a Qwen bbox_2d to [x1, y1, x2, y2] pixels of the original image, clamped to it."""
    w, h = image_size
    x1, y1, x2, y2 = box
    if BOX_COORDS == "absolute":
        # Pixels of the resized model input: image_grid_thw counts patches of patch_size pixels.
        patch = getattr(processor.image_processor, "patch_size", 14)
        _, grid_h, grid_w = [int(v) for v in inputs["image_grid_thw"][0]]
        sx, sy = w / float(grid_w * patch), h / float(grid_h * patch)
    else:
        sx, sy = w / 1000.0, h / 1000.0
    px = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    return [
        min(max(px[0], 0.0), w - 1.0), min(max(px[1], 0.0), h - 1.0),
        min(max(px[2], 0.0), w - 1.0), min(max(px[3], 0.0), h - 1.0),
    ]


def encode_mask(mask) -> str:
    """uint8 0/255 mask -> PNG base64."""
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def segment_box(image: Image.Image, box_xyxy: List[float]):
    """SAM 2 mask for one box prompt. Returns (mask_png_base64, predicted_iou)."""
    inputs = sam_processor(images=image, input_boxes=[[box_xyxy]], return_tensors="pt").to(device)
    with torch.no_grad():
        out = sam_model(**inputs, multimask_output=False)
    masks = sam_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
    mask = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[0].numpy().astype("uint8") * 255
    return encode_mask(mask), float(out.iou_scores.reshape(-1)[0])


def segment_point(image: Image.Image, point_xy: List[float]):
    """SAM 2 mask for one positive point. A single point is ambiguous (object, its top face, the table),
    so ask for SAM's three candidates and keep the one it scores highest. Returns (mask uint8 0/255, iou)."""
    inputs = sam_processor(
        images=image, input_points=[[[point_xy]]], input_labels=[[[1]]], return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out = sam_model(**inputs, multimask_output=True)
    masks = sam_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
    masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
    scores = out.iou_scores.reshape(-1).float().cpu()
    best = int(torch.argmax(scores))
    return masks[best].numpy().astype("uint8") * 255, float(scores[best])


POINT_TAG_RE = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
POINT_TRIPLE_RE = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")
POINT_XY_RE = re.compile(r"<point[^>]*?x\d*=\"([0-9.]+)\"[^>]*?y\d*=\"([0-9.]+)\"")


def parse_molmo_points(text: str, image_size) -> List[List[float]]:
    """Points in pixels from Molmo output. Molmo 2 writes <points coords="idx x y; ...">, x and y scaled
    to 0..1000 (model card). The older Molmo <point x=".." y=".."> form uses 0..100 percent."""
    w, h = image_size
    pts = []
    for coords in POINT_TAG_RE.findall(text):
        for _, x, y in POINT_TRIPLE_RE.findall(coords):
            pts.append([float(x) / 1000.0 * w, float(y) / 1000.0 * h])
    if not pts:
        for x, y in POINT_XY_RE.findall(text):
            pts.append([float(x) / 100.0 * w, float(y) / 100.0 * h])
    return [[min(max(px, 0.0), w - 1.0), min(max(py, 0.0), h - 1.0)] for px, py in pts]


def ground_molmo(image: Image.Image, req: "GroundRequest", t0: float) -> Dict[str, Any]:
    """Molmo grounding: point at the object, grow the point into a SAM 2 mask, return the mask's box so the
    client (primitive_controller.ground_target_vlm) handles it exactly like a Qwen box + mask."""
    import numpy as np
    prompt = f"Point to the {req.target_description} in this overhead image of a tabletop."
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    output_text, _ = run_vlm(messages, req.max_new_tokens, req.temperature)
    vlm_ms = round((time.time() - t0) * 1000, 2)
    points = parse_molmo_points(output_text, image.size)
    if not points:
        return {"success": False, "error": "No point in model output", "raw_output": output_text,
                "inference_time_ms": vlm_ms}

    px, py = points[0]
    w, h = image.size
    half = 6.0   # box around the bare point when no usable mask: the client then falls back to GrabCut
    box_xyxy = [max(px - half, 0.0), max(py - half, 0.0), min(px + half, w - 1.0), min(py + half, h - 1.0)]
    result = {
        "success": True,
        "target": req.target_description,
        "label": req.target_description,
        "point_xy": [round(px, 2), round(py, 2)],
        "box_xyxy": None,
        "image_size": list(image.size),
        "box_coords": "point_1000",
        "mask_png_base64": None,
        "mask_score": None,
        "raw_output": output_text,
        "vlm_time_ms": vlm_ms,
    }
    if sam_model is not None:
        t1 = time.time()
        try:
            mask, score = segment_point(image, [px, py])
            ys, xs = np.nonzero(mask)
            # A mask over a quarter of the frame is the table or the arm, not a tabletop object
            if len(xs) and len(xs) < 0.25 * w * h:
                box_xyxy = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                if req.segment:
                    result["mask_png_base64"], result["mask_score"] = encode_mask(mask), score
            else:
                result["mask_error"] = f"mask rejected ({len(xs)} px)"
        except Exception as e:
            result["mask_error"] = str(e)
        result["sam_time_ms"] = round((time.time() - t1) * 1000, 2)
    result["box_xyxy"] = [round(v, 2) for v in box_xyxy]
    result["inference_time_ms"] = round((time.time() - t0) * 1000, 2)
    return result


@app.post("/ground")
def ground_target(req: GroundRequest):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is still initializing")

    t0 = time.time()
    try:
        image = decode_base64_image(req.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64: {e}")

    if MODEL_FAMILY == "molmo":
        return ground_molmo(image, req, t0)

    # Qwen's native grounding format (bbox_2d = [x1, y1, x2, y2]); asking for another ordering
    # such as Gemini's [ymin, xmin, ymax, xmax] invites axis swaps.
    prompt = (
        f"Locate the {req.target_description} in this overhead image of a tabletop. "
        f"Output its bbox coordinates in JSON format: "
        f"[{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"{req.target_description}\"}}]. "
        f"If it is not visible, output []."
    )
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    output_text, inputs = run_vlm(messages, req.max_new_tokens, req.temperature)
    vlm_ms = round((time.time() - t0) * 1000, 2)

    boxes = parse_qwen_boxes(strip_thinking(output_text))
    if not boxes:
        return {
            "success": False,
            "error": "No bounding box in model output",
            "raw_output": output_text,
            "inference_time_ms": vlm_ms,
        }

    box_xyxy = box_to_pixels(boxes[0]["bbox_2d"], image.size, inputs)
    result = {
        "success": True,
        "target": req.target_description,
        "label": boxes[0]["label"],
        "box_xyxy": [round(v, 2) for v in box_xyxy],   # pixels of the submitted image
        "image_size": list(image.size),                # (width, height)
        "box_coords": BOX_COORDS,
        "mask_png_base64": None,
        "mask_score": None,
        "raw_output": output_text,
        "vlm_time_ms": vlm_ms,
    }

    if req.segment and sam_model is not None:
        t1 = time.time()
        try:
            result["mask_png_base64"], result["mask_score"] = segment_box(image, box_xyxy)
        except Exception as e:
            result["mask_error"] = str(e)
        result["sam_time_ms"] = round((time.time() - t1) * 1000, 2)

    result["inference_time_ms"] = round((time.time() - t0) * 1000, 2)
    return result


@app.post("/generate")
def generate(req: GenerateRequest):
    """
    Generic multimodal generation: images (in order) + prompt -> raw text.
    All prompts (scene perception, task planning) are composed client-side in
    src/planning/vlm_planner_engine.py so there is a single source of truth.
    """
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is still initializing")
    if not req.images_base64:
        raise HTTPException(status_code=400, detail="images_base64 must contain at least one image")

    t0 = time.time()
    try:
        images = [decode_base64_image(b) for b in req.images_base64]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image input: {e}")

    content = []
    for i, img in enumerate(images):
        if i < len(req.image_labels):
            content.append({"type": "text", "text": req.image_labels[i]})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": req.prompt})
    messages = [{"role": "user", "content": content}]

    output_text, _ = run_vlm(messages, req.max_new_tokens, req.temperature)

    return {
        "success": True,
        "text": strip_thinking(output_text),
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
    load_sam()

    if args.tunnel:
        t = threading.Thread(target=run_tunnel, args=(args.port, args.endpoint_file), daemon=True)
        t.start()

    print(f"[VLM Server] Starting Uvicorn on {args.host}:{args.port}...")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
