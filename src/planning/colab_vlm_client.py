"""
src/planning/colab_vlm_client.py

Client interface for connecting to the remote Qwen2.5-VL foundation model
running on a Google Colab Pro NVIDIA L4 GPU instance.

Exposes:
- check_health(): validates remote VRAM allocation and readiness
- ground(): zero-shot 2D visual grounding from overhead frames
- plan(): System 2 multimodal reasoning over dual perspectives (overhead + side)
"""

import os
import sys
import json
import time
import base64
import io
from typing import Optional, Dict, Any, Tuple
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

    def ground(self, image: Any, target_description: str) -> Optional[Dict[str, Any]]:
        """
        Queries Colab Qwen2.5-VL to ground target object in 2D image coordinates.
        Returns dict with keys: 'box_2d_1000', 'confidence', 'orientation_yaw_deg', 'inference_time_ms'.
        """
        if not self.endpoint_url:
            return None
        b64 = self._encode_image(image)
        payload = {
            "image_base64": b64,
            "target_description": target_description,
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

    def plan(
        self,
        overhead_image: Any,
        side_image: Any,
        task_instruction: str,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Queries Colab Qwen2.5-VL for System 2 multimodal reasoning over dual camera streams.
        Returns dict with reasoning, eef_elevation, aperture, planar_error, stage, and serialized_record.
        """
        if not self.endpoint_url:
            return None
        b64_top = self._encode_image(overhead_image)
        b64_side = self._encode_image(side_image)
        payload = {
            "overhead_image_base64": b64_top,
            "side_image_base64": b64_side,
            "task_instruction": task_instruction,
            "telemetry": telemetry or {},
        }
        try:
            resp = requests.post(
                f"{self.endpoint_url}/plan",
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return resp.json()
            print(f"[ColabVLMClient] Planning error {resp.status_code}: {resp.text[:200]}")
            return None
        except Exception as e:
            print(f"[ColabVLMClient] Failed to query Colab planning: {e}")
            return None
