"""
colab/vlm_server.py

Serves the project's VLM (Qwen/Qwen3-VL-8B-Instruct by default; VLM_MODEL_ID overrides it) and SAM 2 on a GPU
behind a Cloudflare tunnel. Runs on Google Colab through colab/launch_vlm.py or colab/vlm_server.ipynb, or on any
machine with a GPU:  python colab/vlm_server.py  (then use http://127.0.0.1:8000 as the VLM URL).

  GET  /health    model id, GPU memory, "ready" or "loading"
  POST /generate  images + prompt -> text. Every prompt is written client side, in ddvla/vlm/prompts.py.
  POST /ground    image + object description -> box (Qwen bbox_2d on a 0 to 1000 scale) + SAM 2 mask

Qwen3.5-9B, the default from log.md Ch. 58 until Ch. 62, still works with VLM_MODEL_ID=Qwen/Qwen3.5-9B. It thinks
before it answers by default. The server turns that off (enable_thinking=False) so answers come back as plain
JSON quickly, and strips any <think> block that still appears.

Qwen3.5's linear-attention layers run on the flash-linear-attention kernels when that package is installed, and
on a much slower PyTorch path otherwise. A warm-up generation at start-up compiles the kernels and stops the
server with a clear message if they fail; VLM_FAST_KERNELS=0 then forces the PyTorch path.

With --tunnel, cloudflared starts in the background and the public HTTPS URL is written to
/content/vlm_endpoint.txt. When trycloudflare.com refuses the tunnel, the server logs why and tries again.
"""

import argparse
import base64
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List

FAST_KERNELS = os.environ.get("VLM_FAST_KERNELS", "1") != "0"
if not FAST_KERNELS:
    sys.modules["fla"] = None   # `import fla` now fails, so transformers takes its PyTorch path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor

app = FastAPI(title="SO-101 VLM server", version="2.0.0")

# Qwen3-VL-8B grounded with no box over 12 mm off where Qwen3.5-9B missed by 20 to 45 mm on the same images,
# and answered perception queries in 10.6 s instead of 15.3 s (log.md Ch. 62)
MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
SAM2_MODEL_ID = os.environ.get("SAM2_MODEL_ID", "facebook/sam2.1-hiera-large")   # "none" disables SAM 2
# Qwen2.5-VL boxes are in pixels of its resized input; Qwen3-VL and Qwen3.5 boxes are on a 0 to 1000 scale
BOX_COORDS = os.environ.get("VLM_BOX_COORDS") or ("absolute" if "qwen2.5" in MODEL_ID.lower() else "relative")
# Vision patch size: 14 for Qwen2.5-VL, 16 for Qwen3-VL and Qwen3.5. Pre-resizing on the right grid sends
# the 512 px views through unchanged instead of shrinking them to 504 px and scaling back up.
PATCH_SIZE = 14 if "qwen2.5" in MODEL_ID.lower() else 16
MAX_PIXELS = 512 * 512
MIN_PIXELS = 256 * 28 * 28

device = "cuda" if torch.cuda.is_available() else "cpu"
model = None
processor = None
sam_model = None
sam_processor = None


def load_model():
    global model, processor
    kernels = ""
    if "qwen3.5" in MODEL_ID.lower():   # only Qwen3.5 has linear-attention layers
        fla = FAST_KERNELS and importlib.util.find_spec("fla") is not None
        kernels = f" (fast linear-attention kernels: {'on' if fla else 'off'})"
    print(f"[VLM Server] Loading {MODEL_ID} on {device}{kernels}...")
    t0 = time.time()
    # shortest_edge and longest_edge are pixel counts here, the image size limits the server sends to the model
    processor = AutoProcessor.from_pretrained(MODEL_ID, size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS})
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    ).eval()
    allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[VLM Server] Model loaded in {time.time() - t0:.1f}s, GPU memory allocated {allocated_gb:.2f} GB")


def warmup():
    """One tiny generation at start-up: compiles the GPU kernels before the first real request, and fails here
    with a clear message instead of in the middle of a run."""
    messages = [{"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (64, 64), "white")},
                                             {"type": "text", "text": "Reply with OK."}]}]
    t0 = time.time()
    try:
        text, _ = run_vlm(messages, max_new_tokens=4, temperature=0.0)
    except Exception as e:
        hint = " Restart with VLM_FAST_KERNELS=0 to use the slower PyTorch path." if FAST_KERNELS else ""
        raise SystemExit(f"[VLM Server] Warm-up generation failed: {e}.{hint}")
    print(f"[VLM Server] Warm-up generation took {time.time() - t0:.1f}s: {text.strip()!r}")


def load_sam():
    """SAM 2 for box-prompted masks. If it fails, /ground still returns boxes and the client segments
    locally with GrabCut, so a SAM problem never takes the VLM down."""
    global sam_model, sam_processor
    if SAM2_MODEL_ID.lower() == "none":
        print("[VLM Server] SAM 2 disabled (SAM2_MODEL_ID=none).")
        return
    try:
        from transformers import Sam2Model, Sam2Processor
        t0 = time.time()
        sam_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
        sam_model = Sam2Model.from_pretrained(SAM2_MODEL_ID).to(device).eval()
        print(f"[VLM Server] SAM 2 loaded: {SAM2_MODEL_ID} in {time.time() - t0:.1f}s")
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
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")


@app.get("/health")
def health():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "device_name": torch.cuda.get_device_name(0),
            "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
            "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3),
            "total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3),
        }
    return {
        "status": "ready" if model is not None else "loading",
        "model_id": MODEL_ID,
        "box_coords": BOX_COORDS,
        "sam_model_id": SAM2_MODEL_ID if sam_model is not None else None,
        "device": device,
        "gpu": gpu_info,
    }


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drops a <think>...</think> block so callers parse only the answer. An unterminated block means the
    reasoning ran out of tokens: keep the text as it is."""
    return THINK_RE.sub("", text).strip()


def run_vlm(messages: List[Dict[str, Any]], max_new_tokens: int, temperature: float):
    """One chat turn through the VLM. Returns (output_text, processor_inputs)."""
    from qwen_vl_utils import process_vision_info

    gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature >= 0.01:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)

    # enable_thinking is read by the Qwen3.5 chat template and ignored by templates without it
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    image_inputs, video_inputs = process_vision_info(messages, image_patch_size=PATCH_SIZE)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True,
                       return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, **gen_kwargs)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return output_text, inputs


def parse_qwen_boxes(text: str) -> List[Dict[str, Any]]:
    """[{"bbox_2d": [x1, y1, x2, y2], "label": ...}, ...] from Qwen output (fenced or bare, list or single
    object). [] when the model reports nothing or the output does not parse."""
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
    """A Qwen bbox_2d to [x1, y1, x2, y2] pixels of the submitted image, clamped to it."""
    w, h = image_size
    x1, y1, x2, y2 = box
    if BOX_COORDS == "absolute":
        # Pixels of the resized model input: image_grid_thw counts patches of patch_size pixels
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


def segment_box(image: Image.Image, box_xyxy: List[float]):
    """SAM 2 mask for one box prompt. Returns (mask PNG as base64, predicted IoU)."""
    inputs = sam_processor(images=image, input_boxes=[[box_xyxy]], return_tensors="pt").to(device)
    with torch.no_grad():
        out = sam_model(**inputs, multimask_output=False)
    masks = sam_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
    mask = masks.reshape(-1, masks.shape[-2], masks.shape[-1])[0].numpy().astype("uint8") * 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), float(out.iou_scores.reshape(-1)[0])


@app.post("/ground")
def ground_target(req: GroundRequest):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is still initializing")
    t0 = time.time()
    try:
        image = decode_base64_image(req.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image_base64: {e}")

    # Qwen's native grounding format; asking for another box ordering invites axis swaps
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
        return {"success": False, "error": "No bounding box in model output", "raw_output": output_text,
                "inference_time_ms": vlm_ms}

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
    """Images (in order) + prompt -> raw text."""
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
    output_text, _ = run_vlm([{"role": "user", "content": content}], req.max_new_tokens, req.temperature)
    return {"success": True, "text": strip_thinking(output_text),
            "inference_time_ms": round((time.time() - t0) * 1000, 2)}


# cloudflared names its API host, api.trycloudflare.com, in some error lines; only a tunnel subdomain is an endpoint
TUNNEL_URL_RE = re.compile(r"https://(?!api\.)[a-zA-Z0-9-]+\.trycloudflare\.com")
TUNNEL_ATTEMPTS = 8


def run_tunnel(port: int = 8000, endpoint_file: str = "/content/vlm_endpoint.txt"):
    """
    Starts cloudflared and writes the public tunnel URL to endpoint_file.

    trycloudflare.com sometimes refuses a new quick tunnel with HTTP 429, and cloudflared then exits without a
    URL. On 2026-11-29 that happened on a Colab VM, which shares its address with many other users, and the same
    command worked a few minutes later (log.md Ch. 62). So an exit without a URL is reported with cloudflared's
    last lines and retried with a growing pause, about 11 minutes in all, inside launch_vlm.py's wait.
    """
    time.sleep(2.0)
    for attempt in range(1, TUNNEL_ATTEMPTS + 1):
        print(f"[Tunnel] Starting cloudflared tunnel on port {port} (attempt {attempt}/{TUNNEL_ATTEMPTS})...")
        try:
            proc = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        except Exception as e:
            print(f"[Tunnel Error] Failed to launch cloudflared: {e}")
            return
        url, last_lines = None, []
        # Keep reading after the URL appears, so the pipe never fills up and stalls cloudflared, and so a tunnel
        # that fails later says so in server.log
        for line in iter(proc.stdout.readline, ""):
            match = TUNNEL_URL_RE.search(line) if url is None else None
            if match:
                url = match.group(0)
                print("\n" + "=" * 60)
                print(f"[TUNNEL ACTIVE] Public Colab VLM Endpoint: {url}")
                print("=" * 60 + "\n")
                with open(endpoint_file, "w") as f:
                    f.write(url)
            elif url is None:
                last_lines = (last_lines + [line.strip()])[-3:]
            elif " ERR " in line:
                print(f"[Tunnel] {line.strip()}")
        proc.wait()
        if url is not None:
            print(f"[Tunnel Error] cloudflared stopped (exit code {proc.returncode}); {url} no longer works.")
            return
        print(f"[Tunnel Error] cloudflared exited (code {proc.returncode}) without a URL: {' | '.join(last_lines)}")
        if attempt < TUNNEL_ATTEMPTS:
            pause = min(30 * attempt, 120)
            print(f"[Tunnel] Trying again in {pause} s...")
            time.sleep(pause)
    print(f"[Tunnel Error] No tunnel after {TUNNEL_ATTEMPTS} attempts. The server itself is still up on port {port}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--tunnel", action="store_true", help="Open a Cloudflare HTTPS tunnel")
    parser.add_argument("--endpoint-file", type=str, default="/content/vlm_endpoint.txt")
    args = parser.parse_args()

    load_model()
    warmup()
    load_sam()
    if args.tunnel:
        threading.Thread(target=run_tunnel, args=(args.port, args.endpoint_file), daemon=True).start()
    print(f"[VLM Server] Starting Uvicorn on {args.host}:{args.port}...")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
