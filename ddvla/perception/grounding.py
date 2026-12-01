"""
Finds objects on the table in the overhead view and returns their pose as (X, Y, yaw) in world metres
and radians. Only the camera image is used, never simulator object positions (log.md Challenge 5).

Modes:
  hsv     color masks. Works for the three cubes; the textured pen and can need "vlm" (log.md Ch. 45).
  vlm     the VLM server returns a box for the object (SAM 2 turns it into a mask on the server, or local
          GrabCut does), and the mask contour gives the centroid and yaw (log.md Challenge 48).
  hybrid  vlm first, hsv when the VLM misses.

The VLM is never asked for yaw: it guesses angles rather than measuring them.
"""
import base64
import io
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ..config import CONFIG, in_perception_workspace
from ..vlm.prompts import grounding_query
from .camera import OverheadCamera

Pose = Tuple[float, float, float]   # (x, y, yaw_rad)


class ObjectLocator:
    VLM_INPUT_PIXELS = 512 * 512  # the server's max_pixels, so the zoomed crop is not shrunk again

    def __init__(self, mode: str = "hsv", vlm=None, camera: Optional[OverheadCamera] = None, zoom: bool = True):
        """
        mode    "hsv", "vlm" or "hybrid"
        vlm     anything with ground(image, description) -> dict | None (ddvla.vlm.RemoteVLM); None = HSV only
        zoom    crop to the table workspace and enlarge it before VLM grounding
        """
        self.mode = mode.lower()
        self.vlm = vlm
        self.camera = camera or OverheadCamera()
        self.zoom = zoom
        self.cache: Dict[str, Pose] = {}

    def clear_cache(self):
        """Forget cached poses (after an object moved or the scene reset)."""
        self.cache.clear()

    def locate(self, img_rgb: np.ndarray, target: str, mode: Optional[str] = None,
               use_cache: bool = True) -> Optional[Pose]:
        """(X, Y, yaw) of `target` (a color key such as "red" or "soda") in the overhead frame, or None."""
        key = target.lower().strip()
        if use_cache and key in self.cache:
            return self.cache[key]
        mode = (mode or self.mode).lower()
        pose = None
        if mode in ("vlm", "hybrid"):
            pose = self.locate_with_vlm(img_rgb, target)
            if pose is None and mode == "hybrid":
                print(f"[Grounding] VLM missed '{target}'; trying HSV.")
                pose = self.locate_with_hsv(img_rgb, target)
        else:
            pose = self.locate_with_hsv(img_rgb, target)
        if pose is not None:
            self.cache[key] = pose
        return pose

    # ------------------------------------------------------------------
    # HSV color masks
    # ------------------------------------------------------------------

    def locate_with_hsv(self, img_rgb: np.ndarray, target: str) -> Optional[Pose]:
        found = self.detect_color(img_rgb, target)
        if found is None:
            return None
        u, v, yaw = found
        world_x, world_y = self.camera.pixel_to_table(u, v)
        return float(world_x), float(world_y), float(yaw)

    def detect_color(self, img_rgb: np.ndarray, color_name: str) -> Optional[Tuple[float, float, float]]:
        """
        Pixel centroid (u, v) and yaw of the largest blob of `color_name`. Blobs outside the contour area
        limits or outside the perception sector around the base (the arm, the base, the floor) are ignored.
        """
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        color = color_name.lower().strip()

        if "red" in color:
            m1 = cv2.inRange(hsv, (0, 70, 70), (10, 255, 255))
            m2 = cv2.inRange(hsv, (170, 70, 70), (180, 255, 255))
            mask = m1 | m2
        elif "green" in color:
            mask = cv2.inRange(hsv, (45, 70, 70), (80, 255, 255))
        elif "blue" in color:
            mask = cv2.inRange(hsv, (97, 50, 50), (125, 255, 255))
        elif "yellow" in color or "pen" in color:
            mask = cv2.inRange(hsv, (20, 70, 70), (38, 255, 255))
        elif "can" in color or "soda" in color or "coke" in color or "cyan" in color:
            mask = cv2.inRange(hsv, (80, 40, 50), (96, 255, 255))
        else:
            return None

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if CONFIG.CONTOUR_AREA_MIN <= area <= CONFIG.CONTOUR_AREA_MAX:
                pose = self.contour_pose(cnt, color)
                if pose is not None:
                    u, v, yaw = pose
                    if in_perception_workspace(*self.camera.pixel_to_table(u, v)):
                        candidates.append((area, u, v, yaw))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2], candidates[0][3]

    @staticmethod
    def contour_pose(cnt: np.ndarray, target_desc: str) -> Optional[Tuple[float, float, float]]:
        """(u, v, yaw_rad) of one object contour, whatever produced its mask (HSV, SAM 2, GrabCut).
        yaw follows world axes: u maps to world Y and v to world X (see OverheadCamera.pixel_to_table)."""
        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            return None
        u = float(M["m10"] / M["m00"])
        v = float(M["m01"] / M["m00"])
        desc = target_desc.lower()
        pts = cv2.boxPoints(cv2.minAreaRect(cnt))
        d01 = float(np.linalg.norm(pts[0] - pts[1]))
        d12 = float(np.linalg.norm(pts[1] - pts[2]))
        aspect = max(d01, d12) / (min(d01, d12) + 1e-5)
        if aspect > 1.8:
            # Slender object (pen): yaw of the long axis
            edge = pts[0] - pts[1] if d01 > d12 else pts[1] - pts[2]
            yaw = float(np.arctan2(edge[0], edge[1]))
        elif "can" in desc or "soda" in desc or "coke" in desc or "cyan" in desc:
            # Round can: any jaw orientation works
            yaw = 0.0
        else:
            # Square cube: face orientation is only defined modulo 90 deg. Its diagonal (56.6 mm) exceeds the
            # jaw aperture (55.2 mm), so the jaws must clamp across faces (log.md Challenge 42).
            edge = pts[0] - pts[1]
            yaw = float(np.arctan2(edge[0], edge[1]))
            yaw = float((yaw + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0)
        return u, v, yaw

    # ------------------------------------------------------------------
    # VLM box + mask
    # ------------------------------------------------------------------

    def locate_with_vlm(self, img_rgb, target: str) -> Optional[Pose]:
        """
        Open-vocabulary grounding on the raw overhead frame:
          1. crop to the table workspace and enlarge to the VLM's pixel budget, so small objects get about
             4x more pixels (boxes are mapped back to the full frame afterwards)
          2. the VLM returns a box; the server's SAM 2 turns it into a mask (local GrabCut when it does not)
          3. the mask contour gives the centroid and yaw, the same geometry the HSV path uses
        """
        if self.vlm is None:
            print(f"[Grounding] No VLM configured; cannot ground '{target}' without HSV.")
            return None
        if isinstance(img_rgb, np.ndarray):
            pil_img = Image.fromarray(img_rgb)
        else:
            pil_img = img_rgb
            img_rgb = np.asarray(pil_img.convert("RGB"))
        h, w = img_rgb.shape[:2]

        # Workspace zoom: crop to the table and upscale to the pixel budget (multiple of 32 px for Qwen)
        cx1, cy1, cx2, cy2 = self.camera.workspace_crop() if self.zoom else (0, 0, w, h)
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        s = (self.VLM_INPUT_PIXELS / float(crop_w * crop_h)) ** 0.5
        send_w, send_h = max(32, int(crop_w * s) // 32 * 32), max(32, int(crop_h * s) // 32 * 32)
        vlm_img = pil_img.crop((cx1, cy1, cx2, cy2)).resize((send_w, send_h), Image.LANCZOS)
        sx, sy = send_w / float(crop_w), send_h / float(crop_h)

        def to_full(b):
            """Box in sent-image pixels -> box in full-frame pixels."""
            return [b[0] / sx + cx1, b[1] / sy + cy1, b[2] / sx + cx1, b[3] / sy + cy1]

        query = grounding_query(target)
        try:
            res = self.vlm.ground(vlm_img, query)
        except Exception as e:
            print(f"[VLM Grounding] Query for '{query}' failed: {e}")
            return None
        if not res or not res.get("success") or len(res.get("box_xyxy") or []) != 4:
            if res is not None:
                print(f"[VLM Grounding] No box for '{query}': {str(res.get('raw_output', res.get('error')))[:120]}")
            return None

        box = to_full([float(b) for b in res["box_xyxy"]])
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            print(f"[VLM Grounding] Box for '{query}' is too small: {[round(b) for b in box]}")
            return None
        mask = None
        if res.get("mask_png_base64"):
            # SAM ran on the enlarged crop; shrink its mask back and paste it into the full frame
            m = Image.open(io.BytesIO(base64.b64decode(res["mask_png_base64"]))).convert("L")
            m = m.resize((crop_w, crop_h), Image.BILINEAR)
            mask = np.zeros((h, w), bool)
            mask[cy1:cy2, cx1:cx2] = np.asarray(m) > 127
        print(f"[VLM Grounding] '{query}' box {[round(b) for b in box]} "
              f"(SAM IoU {res.get('mask_score')}, {res.get('inference_time_ms', 0)}ms)")
        return self._pose_from_box(img_rgb, box, target, mask=mask)

    @staticmethod
    def _expand_box(box_xyxy, img_w: int, img_h: int, frac: float = 0.15, min_px: int = 4):
        """Integer box grown by frac of its size (at least min_px), clamped to the image."""
        x1, y1, x2, y2 = [float(b) for b in box_xyxy]
        mx = max(min_px, frac * (x2 - x1))
        my = max(min_px, frac * (y2 - y1))
        return (
            int(max(0, np.floor(x1 - mx))), int(max(0, np.floor(y1 - my))),
            int(min(img_w - 1, np.ceil(x2 + mx))), int(min(img_h - 1, np.ceil(y2 + my))),
        )

    def _grabcut_mask(self, img_rgb: np.ndarray, box_xyxy) -> Optional[np.ndarray]:
        """Local fallback when no SAM 2 mask came back: GrabCut started from the slightly grown box."""
        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = self._expand_box(box_xyxy, w, h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        gc_mask = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), gc_mask, (x1, y1, x2 - x1, y2 - y1),
                        bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return None
        return np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD))

    def _pose_from_box(self, img_rgb: np.ndarray, box_xyxy, target: str,
                       mask: Optional[np.ndarray] = None) -> Optional[Pose]:
        """Box (+ optional mask) to tabletop pose. Mask order: SAM 2, else GrabCut, else the box center, yaw 0."""
        h, w = img_rgb.shape[:2]
        seg = "SAM2"
        if mask is None or not mask.any():
            mask, seg = self._grabcut_mask(img_rgb, box_xyxy), "GrabCut"

        pose = None
        if mask is not None:
            # Keep only pixels near the box, so a mask that leaks onto a neighbour or the arm is cut off
            x1, y1, x2, y2 = self._expand_box(box_xyxy, w, h)
            clipped = np.zeros((h, w), np.uint8)
            clipped[y1:y2 + 1, x1:x2 + 1] = mask[y1:y2 + 1, x1:x2 + 1].astype(np.uint8)
            contours, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [c for c in contours if cv2.contourArea(c) >= 6]
            if contours:
                pose = self.contour_pose(max(contours, key=cv2.contourArea), target)

        if pose is None:
            seg = "box center"
            pose = ((box_xyxy[0] + box_xyxy[2]) / 2.0, (box_xyxy[1] + box_xyxy[3]) / 2.0, 0.0)
            print(f"[VLM Grounding] No usable mask for '{target}'; using the box center and yaw 0.")

        u, v, yaw = pose
        world_x, world_y = self.camera.pixel_to_table(u, v)
        if not in_perception_workspace(world_x, world_y):
            print(f"[VLM Grounding] '{target}' grounded outside the workspace: X={world_x:.3f}m, Y={world_y:.3f}m")
            return None
        print(f"[VLM Grounding] '{target}' at pixel ({u:.1f}, {v:.1f}) via {seg} -> "
              f"X={world_x:.4f}m, Y={world_y:.4f}m, Yaw={np.degrees(yaw):+.1f} deg")
        return float(world_x), float(world_y), float(yaw)
