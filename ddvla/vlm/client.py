"""
HTTP client for the VLM server in colab/vlm_server.py, which runs on a Colab GPU behind a Cloudflare tunnel
(or locally for testing).

  GET  /health    model id, GPU memory, ready or loading
  POST /generate  images + prompt -> text (task planning, scene perception, setup B's moves)
  POST /ground    overhead image + object description -> box and SAM 2 mask
"""
import base64
import io
import os
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from PIL import Image


class VLMClient:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def health(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.url}/health", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            return {"status": "error", "code": resp.status_code, "text": resp.text}
        except Exception as e:
            return {"status": "unreachable", "error": str(e)}

    def generate(self, images: List[Any], prompt: str, image_labels: Optional[List[str]] = None,
                 max_new_tokens: int = 768, temperature: float = 0.0) -> Optional[Dict[str, Any]]:
        """Returns {"success", "text", "inference_time_ms"}, or None when the request fails."""
        payload = {
            "images_base64": [encode_image(im) for im in images],
            "prompt": prompt,
            "image_labels": image_labels or [],
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        }
        return self._post("/generate", payload)

    def ground(self, image: Any, description: str, segment: bool = True) -> Optional[Dict[str, Any]]:
        """
        Returns {"success", "box_xyxy" (pixels of the submitted image), "mask_png_base64" (SAM 2 mask or
        None), "mask_score", "inference_time_ms"}, or None when the request fails.
        """
        payload = {"image_base64": encode_image(image), "target_description": description, "segment": segment}
        return self._post("/ground", payload)

    def _post(self, route: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            resp = requests.post(f"{self.url}{route}", json=payload, timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            print(f"[VLMClient] {route} error {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"[VLMClient] {route} failed: {e}")
        return None


def encode_image(image: Any) -> str:
    """numpy array, PIL image or file path -> base64 JPEG (files are sent as they are)."""
    if isinstance(image, str):
        if os.path.exists(image):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        return image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise ValueError(f"Unsupported image type: {type(image)}")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
