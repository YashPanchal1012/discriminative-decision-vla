"""
src/planning/colab_vlm_client.py

Client interface for connecting to the remote Qwen VLM
served from a Google Colab GPU instance (colab/vlm_server.py).

Exposes:
- check_health(): validates remote VRAM allocation and readiness
- ground(): zero-shot 2D visual grounding from overhead frames
- generate(): images + prompt -> text (scene perception and task planning)
"""

import os
import sys
import json
import time
import base64
import io
from typing import Optional, Dict, Any, List
import requests
import numpy as np
from PIL import Image


class ColabVLMClient:
    def __init__(self, endpoint_url: Optional[str] = None, timeout: float = 60.0):
        self.endpoint_url = (endpoint_url or os.environ.get("COLAB_VLM_URL") or "").rstrip("/")
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.endpoint_url)

    def set_endpoint(self, url: str):
        self.endpoint_url = url.rstrip("/")

    def check_health(self) -> Dict[str, Any]:
        """Queries /health to check model status and GPU VRAM statistics."""
        if not self.endpoint_url:
            return {"status": "unconfigured"}
        try:
            resp = requests.get(f"{self.endpoint_url}/health", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            return {"status": "error", "code": resp.status_code, "text": resp.text}
        except Exception as e:
            return {"status": "unreachable", "error": str(e)}

    @staticmethod
    def _encode_image(image: Any) -> str:
        """Converts numpy array, PIL Image, or file path to base64 JPEG string."""
        if isinstance(image, str):
            if os.path.exists(image):
                with open(image, "rb") as f:
                    return base64.b64encode(f.read()).decode("utf-8")
            return image
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            pil_img = image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def ground(self, image: Any, target_description: str, segment: bool = True) -> Optional[Dict[str, Any]]:
        """
        Queries the Colab VLM to ground target object in 2D image coordinates.
        Returns dict with keys: 'success', 'box_xyxy' ([x1, y1, x2, y2] pixels of the submitted image),
        'mask_png_base64' (SAM 2 mask, or None when SAM is off or segment=False), 'mask_score',
        'inference_time_ms'.
        """
        if not self.endpoint_url:
            return None
        b64 = self._encode_image(image)
        payload = {
            "image_base64": b64,
            "target_description": target_description,
            "segment": segment,
        }
        try:
            resp = requests.post(
                f"{self.endpoint_url}/ground",
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return resp.json()
            print(f"[ColabVLMClient] Grounding error {resp.status_code}: {resp.text[:200]}")
            return None
        except Exception as e:
            print(f"[ColabVLMClient] Failed to query Colab grounding: {e}")
            return None

    def generate(
        self,
        images: List[Any],
        prompt: str,
        image_labels: Optional[List[str]] = None,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Generic multimodal generation on the Colab VLM (POST /generate).
        Returns {"success", "text", "inference_time_ms"} or None on transport failure.
        """
        if not self.endpoint_url:
            return None
        payload = {
            "images_base64": [self._encode_image(im) for im in images],
            "prompt": prompt,
            "image_labels": image_labels or [],
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }
        try:
            resp = requests.post(f"{self.endpoint_url}/generate", json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            print(f"[ColabVLMClient] Generate error {resp.status_code}: {resp.text[:200]}")
            return None
        except Exception as e:
            print(f"[ColabVLMClient] Failed to query Colab generate: {e}")
            return None
