"""
Low-Level Motion Primitive Controller & Real-Time Overhead Visual Grounding
for SO-101 (SO-ARM100) 6-DOF Robotic Arm.

Designed for 100% Sim-to-Real Transferability:
- Zero references to simulator ground-truth object memory (env.sim.data.body_xpos / qpos object slices).
- Operates strictly on physical robot sensors:
    1. Proprioception: Joint encoders & Forward Kinematics (EEF position [X, Y, Z]).
    2. Vision: 2D pixel alignment from calibrated overhead camera (birdview).
- Uses Absolute Joint Position Control with S-curve kinematic trajectories.
"""
import os
import json
import time
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import cv2
from PIL import Image
from scipy.optimize import minimize
import mujoco

try:
    from config import SO101Config, CONFIG, in_perception_workspace
except ImportError:
    from src.config import SO101Config, CONFIG, in_perception_workspace


class OverheadVisualGrounding:
    """
    Detects 2D object pixel coordinates and converts them to tabletop metric coordinates.
    Calibrated for the overhead camera at [-0.2, 0.0, 3.0] with fovy=45.0 viewing the 4cm cube top face.
    """

    VLM_INPUT_PIXELS = 512 * 512  # matches the Colab server's max_pixels, so the zoomed crop is not shrunk again

    def __init__(
        self,
        img_width: int = 512,
        img_height: int = 512,
        cam_pos: np.ndarray = np.array([-0.2, 0.0, 3.0]),
        cube_top_z: float = 0.840,
        fovy: float = 45.0,
        perception_mode: str = "hsv",
        vlm_model: str = "gemini-3.5-flash-lite",
        api_key: Optional[str] = None,
        colab_url: Optional[str] = None,
        vlm_zoom: bool = True,
    ):
        if isinstance(img_width, str):
            perception_mode = img_width
            img_width = 512
        if isinstance(img_height, str):
            img_height = 512
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.cam_pos = cam_pos
        self.cube_top_z = cube_top_z
        self.fovy = fovy
        self.focal_length = (img_height / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
        self.dz = cam_pos[2] - cube_top_z
        self.perception_mode = perception_mode.lower()
        self.vlm_model = vlm_model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.colab_url = colab_url or os.environ.get("COLAB_VLM_URL")
        self.vlm_zoom = vlm_zoom  # crop to the table workspace before VLM grounding
        self.target_cache: Dict[str, Tuple[float, float, float]] = {}

    def clear_cache(self):
        """Clears cached target locations (e.g. after moving an object or resetting environment)."""
        self.target_cache.clear()

    def detect_color_centroid(
        self, img_rgb: np.ndarray, color_name: str
    ) -> Optional[Tuple[float, float, float]]:
        """
        Extracts 2D pixel centroid (u, v) and object orientation angle (yaw_rad)
        using HSV color segmentation and oriented bounding box analysis.
        Filters out arm links, base mounts, and floor/wall textures by enforcing the
        perception sector around the base (config.in_perception_workspace) and contour area limits.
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

        # Clean noise with morphological operators
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Enforce object area bounds (rejects small noise and large robot base/links)
            if 15 <= area <= 500:
                pose = self._contour_pose(cnt, color)
                if pose is not None:
                    u, v, yaw = pose
                    # Reachable tabletop sector only (rejects the robot base, r < 0.14 m from it)
                    if in_perception_workspace(*self.pixel_to_table_coords(u, v)):
                        candidates.append((area, u, v, yaw))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2], candidates[0][3]

    @staticmethod
    def _contour_pose(cnt: np.ndarray, target_desc: str) -> Optional[Tuple[float, float, float]]:
        """(u, v, yaw_rad) of one object contour, whatever produced its mask (HSV, SAM 2, GrabCut).
        yaw follows world axes: u maps to world Y and v to world X (see pixel_to_table_coords)."""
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
            # Slender object (pen): extract principal long-axis yaw
            edge = pts[0] - pts[1] if d01 > d12 else pts[1] - pts[2]
            yaw = float(np.arctan2(edge[0], edge[1]))
        elif "can" in desc or "soda" in desc or "coke" in desc or "cyan" in desc:
            # Rotationally symmetric cylinder: any jaw orientation works
            yaw = 0.0
        else:
            # Square cube: face orientation is only defined modulo 90 deg. Its diagonal
            # (56.6 mm) exceeds the jaw aperture (55.2 mm), so jaws must clamp across faces.
            # For an unknown compact object this is still a valid face-aligned guess.
            edge = pts[0] - pts[1]
            yaw = float(np.arctan2(edge[0], edge[1]))
            yaw = float((yaw + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0)
        return u, v, yaw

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
        """Class-agnostic local fallback when no SAM 2 mask is available: GrabCut initialised from the
        (slightly grown) box. Outside the box is treated as definite background."""
        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = self._expand_box(box_xyxy, w, h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        gc_mask = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(
                cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), gc_mask, (x1, y1, x2 - x1, y2 - y1),
                bgd, fgd, 5, cv2.GC_INIT_WITH_RECT,
            )
        except cv2.error:
            return None
        return np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD))

    def _pose_from_box(
        self,
        img_rgb: np.ndarray,
        box_xyxy,
        target_desc: str,
        mask: Optional[np.ndarray] = None,
        source: str = "VLM",
    ) -> Optional[Tuple[float, float, float]]:
        """Turns a grounded box (+ optional mask) into a tabletop (X, Y, yaw_rad).
        Mask order: given mask (SAM 2), else GrabCut in the box, else the box center with yaw 0."""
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
                pose = self._contour_pose(max(contours, key=cv2.contourArea), target_desc)

        if pose is None:
            seg = "box center"
            pose = ((box_xyxy[0] + box_xyxy[2]) / 2.0, (box_xyxy[1] + box_xyxy[3]) / 2.0, 0.0)
            print(f"[{source} Grounding] No usable mask for '{target_desc}'; using box center and yaw 0.")

        u, v, yaw = pose
        world_x, world_y = self.pixel_to_table_coords(u, v)
        if not in_perception_workspace(world_x, world_y):
            print(f"[{source} Grounding] '{target_desc}' grounded outside reachable workspace: X={world_x:.3f}m, Y={world_y:.3f}m")
            return None
        print(f"[{source} Grounding] '{target_desc}' at pixel ({u:.1f}, {v:.1f}) via {seg} -> "
              f"World X={world_x:.4f}m, Y={world_y:.4f}m, Yaw={np.degrees(yaw):+.1f}°")
        return float(world_x), float(world_y), float(yaw)

    def table_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """Inverse of pixel_to_table_coords: tabletop (X, Y) to image (u, v)."""
        u = self.img_width / 2.0 + (y - self.cam_pos[1]) / self.dz * self.focal_length
        v = self.img_height / 2.0 + (x - self.cam_pos[0]) / self.dz * self.focal_length
        return float(u), float(v)

    def workspace_crop(self, margin_m: float = 0.02) -> Tuple[int, int, int, int]:
        """Pixel box (x1, y1, x2, y2) bounding the perception sector. The overhead camera sees far more
        than the table, so objects are only 10 to 20 px wide in the full frame."""
        bx, by = CONFIG.ROBOT_BASE_XY
        r_max = CONFIG.PERCEPTION_RADIUS_M[1]
        y_half = r_max * np.sin(np.radians(min(CONFIG.PERCEPTION_BEARING_MAX_DEG, 90.0)))
        u1, v1 = self.table_to_pixel(CONFIG.PERCEPTION_MIN_X - margin_m, by - y_half - margin_m)
        u2, v2 = self.table_to_pixel(bx + r_max + margin_m, by + y_half + margin_m)
        return (
            int(max(0, np.floor(min(u1, u2)))), int(max(0, np.floor(min(v1, v2)))),
            int(min(self.img_width, np.ceil(max(u1, u2)))), int(min(self.img_height, np.ceil(max(v1, v2)))),
        )

    def pixel_to_table_coords(self, u: float, v: float) -> Tuple[float, float]:
        """Projects (u, v) image pixel onto horizontal tabletop plane (X, Y)."""
        u_c = u - (self.img_width / 2.0)
        v_c = v - (self.img_height / 2.0)
        # '+' is correct because frames are vertically flipped on capture ([::-1]); with '-' X mirrors
        # about cam_pos[0] and every grasp lands 2-16 cm off target (see log.md Challenge 41).
        world_x = self.cam_pos[0] + (v_c / self.focal_length) * self.dz
        world_y = self.cam_pos[1] + (u_c / self.focal_length) * self.dz
        return float(world_x), float(world_y)

    def ground_target_vlm(
        self,
        img_rgb: np.ndarray,
        target_desc: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Open-vocabulary grounding on the raw overhead RGB frame (no color tables):
          0. The frame is cropped to the table workspace and enlarged to the VLM's pixel budget, so small
             objects get about 4x more pixels (boxes are mapped back to the full frame afterwards).
          1. A VLM picks the object and returns a box (Colab Qwen in its native bbox_2d format,
             else Gemini in its native box_2d [ymin, xmin, ymax, xmax] 0..1000 format).
          2. The box is turned into a pixel mask (SAM 2 on the Colab server, else local GrabCut).
          3. Centroid and yaw come from the mask contour, the same geometry the HSV path uses, and the
             centroid is projected onto the tabletop plane.
        The VLM is never asked for yaw: it guesses angles rather than measuring them.
        """
        from PIL import Image
        if isinstance(img_rgb, np.ndarray):
            pil_img = Image.fromarray(img_rgb)
        else:
            pil_img = img_rgb
            img_rgb = np.asarray(pil_img.convert("RGB"))
        h, w = img_rgb.shape[:2]

        # Workspace zoom: crop to the table and upscale to the VLM pixel budget (multiple of 32 px for Qwen).
        if self.vlm_zoom:
            cx1, cy1, cx2, cy2 = self.workspace_crop()
        else:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        s = (self.VLM_INPUT_PIXELS / float(crop_w * crop_h)) ** 0.5
        send_w, send_h = max(32, int(crop_w * s) // 32 * 32), max(32, int(crop_h * s) // 32 * 32)
        vlm_img = pil_img.crop((cx1, cy1, cx2, cy2)).resize((send_w, send_h), Image.LANCZOS)
        sx, sy = send_w / float(crop_w), send_h / float(crop_h)

        def to_full(b):
            """Box in sent-image pixels -> box in full-frame pixels."""
            return [b[0] / sx + cx1, b[1] / sy + cy1, b[2] / sx + cx1, b[3] / sy + cy1]

        # Disambiguate simple color words into precise semantic object queries. Describe what the camera
        # sees: from straight above the can shows its red top, and "soda can" alone matched the grey pen.
        t_clean = target_desc.lower().strip()
        if t_clean in ["red", "green", "blue"]:
            semantic_target = f"{t_clean} square cube"
        elif "pen" in t_clean or t_clean == "yellow":
            semantic_target = "pen lying on the table (not the yellow robot arm)"
        elif "can" in t_clean or "soda" in t_clean or "coke" in t_clean:
            semantic_target = "red soda can seen from above"
        else:
            semantic_target = target_desc

        # 1. Prefer the remote Colab Qwen + SAM 2 server if configured
        target_colab_url = self.colab_url or os.environ.get("COLAB_VLM_URL")
        if target_colab_url:
            try:
                try:
                    from planning.colab_vlm_client import ColabVLMClient
                except ImportError:
                    from src.planning.colab_vlm_client import ColabVLMClient
                res = ColabVLMClient(endpoint_url=target_colab_url).ground(vlm_img, semantic_target)
                if res and res.get("success") and len(res.get("box_xyxy") or []) == 4:
                    box = to_full([float(b) for b in res["box_xyxy"]])
                    mask = None
                    if res.get("mask_png_base64"):
                        import base64
                        import io
                        # SAM ran on the enlarged crop; shrink its mask back and paste it into the full frame
                        m = Image.open(io.BytesIO(base64.b64decode(res["mask_png_base64"]))).convert("L")
                        m = m.resize((crop_w, crop_h), Image.BILINEAR)
                        mask = np.zeros((h, w), bool)
                        mask[cy1:cy2, cx1:cx2] = np.asarray(m) > 127
                    if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
                        print(f"[Colab VLM] '{semantic_target}' box {[round(b) for b in box]} "
                              f"(SAM IoU {res.get('mask_score')}, {res.get('inference_time_ms', 0)}ms)")
                        return self._pose_from_box(img_rgb, box, target_desc, mask=mask, source="Colab VLM")
                elif res is not None:
                    print(f"[Colab VLM] No box for '{semantic_target}': {str(res.get('raw_output', res.get('error')))[:120]}")
            except Exception as e:
                print(f"[Colab Grounding Fallback] Warning: Colab VLM query failed ({e}), falling back to Gemini API.")

        # 2. Fallback to Gemini API
        effective_key = api_key or self.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not effective_key:
            print("[VLM Grounding] Error: No Gemini API key provided and Colab server unavailable. Skipping VLM grounding.")
            return None

        prompt = f"""You are a high-precision robotic vision system for an SO-101 manipulator.
You are given a {send_w}x{send_h} overhead top-down camera view of a tabletop workspace.
Target object to locate: "{semantic_target}"

Locate the target object ("{semantic_target}") resting on the table.
CRITICAL: Do NOT select any parts of the robot arm or base (the robot arm is yellow and black). Select ONLY the target manipulation object resting on the table surface.
Return ONLY valid JSON:
{{
  "target_name": "{semantic_target}",
  "box_2d": [ymin, xmin, ymax, xmax], // Bounding box normalized to 0..1000 (0=top/left, 1000=bottom/right)
  "confidence": 0.95
}}
"""
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=effective_key)
        except Exception as e:
            print(f"[VLM Grounding] Failed to import google.genai: {e}")
            return None

        primary_model = model or self.vlm_model or "gemini-3.5-flash-lite"
        candidate_models = [primary_model]
        for fallback in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]:
            if fallback not in candidate_models:
                candidate_models.append(fallback)

        response = None
        for m_name in candidate_models:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=m_name,
                        contents=[vlm_img, prompt],
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                        ),
                    )
                    break
                except Exception:
                    time.sleep(1.0)
            if response is not None and getattr(response, "text", None):
                break

        if response is None or not getattr(response, "text", None):
            print(f"[VLM Grounding] Failed to query VLM across candidate models {candidate_models}.")
            return None

        raw_text = response.text.strip()
        print(f"[VLM Grounding DEBUG] Query for '{target_desc}' ({semantic_target}): {raw_text[:120]}")
        try:
            data = json.loads(raw_text)
        except Exception:
            # Simple syntax repair
            import re
            cleaned = re.sub(r"^```[a-z]*\s*", "", raw_text)
            cleaned = re.sub(r"\s*```$", "", cleaned)
            try:
                data = json.loads(cleaned)
            except Exception as e:
                print(f"[VLM Grounding] JSON parse error: {e}. Raw text: {raw_text[:120]}")
                return None
        if isinstance(data, list):
            data = data[0] if data and isinstance(data[0], dict) else {}

        confidence = float(data.get("confidence", 1.0))
        if confidence < 0.35:
            print(f"[VLM Grounding] Low confidence ({confidence:.2f}) returned for '{target_desc}'.")
            return None

        box = data.get("box_2d") or data.get("box_2d_1000")
        if not box or len(box) != 4:
            print(f"[VLM Grounding] Missing bounding box in response: {data}")
            return None
        ymin, xmin, ymax, xmax = [float(b) for b in box]
        if (xmax <= xmin) or (ymax <= ymin) or (xmax - xmin < 2 and ymax - ymin < 2):
            print(f"[VLM Grounding] Invalid empty bounding box returned: {box}")
            return None
        if ymin <= 5 and xmin <= 5 and ymax >= 995 and xmax >= 995:
            print(f"[VLM Grounding] Full-frame box returned (undetected): {box}")
            return None
        scale = 1.0 if max(box) <= 1.0 else 1000.0
        box_xyxy = to_full([xmin / scale * send_w, ymin / scale * send_h, xmax / scale * send_w, ymax / scale * send_h])
        return self._pose_from_box(img_rgb, box_xyxy, target_desc, source="Gemini")

    def locate_target(
        self,
        img_rgb: np.ndarray,
        target_desc: str,
        mode: Optional[str] = None,
        use_cache: bool = True,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Finds (X, Y, yaw_rad) world state of target from overhead RGB frame.
        Supports:
          - 'vlm': Direct zero-shot visual grounding on raw RGB frame without color masks.
          - 'hybrid': Attempts VLM grounding first; falls back to classical HSV on failure.
          - 'hsv': Classical HSV color segmentation and oriented bounding box fitting.
        """
        target_key = target_desc.lower().strip()
        if use_cache and target_key in self.target_cache:
            return self.target_cache[target_key]

        active_mode = (mode or self.perception_mode).lower()

        res = None
        if active_mode == "vlm":
            res = self.ground_target_vlm(img_rgb, target_desc)
        elif active_mode == "hybrid":
            res = self.ground_target_vlm(img_rgb, target_desc)
            if res is None:
                print(f"[Perception Hybrid] VLM grounding missed '{target_desc}'. Falling back to HSV...")
                res_hsv = self.detect_color_centroid(img_rgb, target_desc)
                if res_hsv is not None:
                    u, v, yaw = res_hsv
                    world_x, world_y = self.pixel_to_table_coords(u, v)
                    res = (float(world_x), float(world_y), float(yaw))
        else:  # default 'hsv'
            res_hsv = self.detect_color_centroid(img_rgb, target_desc)
            if res_hsv is not None:
                u, v, yaw = res_hsv
                world_x, world_y = self.pixel_to_table_coords(u, v)
                res = (float(world_x), float(world_y), float(yaw))

        if res is not None:
            self.target_cache[target_key] = res
        return res


class SO101PrimitiveController:
    """
    Executes the 6 high-level VLA action primitives on SO-101 using
    strictly proprioception (FK) and absolute joint position trajectories.
    """

    # Gripper action conventions for SO-101
    GRIPPER_OPEN = CONFIG.GRIPPER_OPEN_CMD
    GRIPPER_CLOSE = CONFIG.GRIPPER_CLOSE_CMD

    # Key elevation thresholds (in meters)
    ELEVATION_HOVER = CONFIG.ELEVATION_HOVER           # Pre-grasp alignment height (14cm above table)
    ELEVATION_GRASP_CUBE = CONFIG.ELEVATION_GRASP_CUBE # Table grasp height for 4cm cubes
    ELEVATION_GRASP_PEN = CONFIG.ELEVATION_GRASP_PEN   # Table grasp height for the 19 mm pen
    ELEVATION_GRASP_CAN = CONFIG.ELEVATION_GRASP_CAN   # Table grasp height for the 76 mm soda can
    ELEVATION_GRASP = CONFIG.ELEVATION_GRASP_DEFAULT   # Default grasp height alias
    ELEVATION_LIFTED = CONFIG.ELEVATION_LIFTED         # Successful lift height

    # Safe park pose: same fold as before, panned past the reach sector (|bearing| <= 55 deg) so the arm
    # lies over the base, off the table, and never occludes or adds yellow to the overhead view.
    # The old pan of 0.80 rad parked the arm over the table at bearing ~ -46 deg (log.md Challenge 47).
    Q_PARK = np.array([1.85, -0.30, 0.80, -0.30, 0.0])

    def __init__(self, env, visual_grounding: Optional[OverheadVisualGrounding] = None):
        self.env = env
        self.vision = visual_grounding or OverheadVisualGrounding()
        self.site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
        self.arm_joints = env.robots[0].joint_indexes

        # Discover gripper joint dynamically (Issue 10)
        if hasattr(env, "robots") and len(env.robots) > 0:
            robot = env.robots[0]
            if hasattr(robot, "_ref_gripper_joint_pos_indexes") and "right" in robot._ref_gripper_joint_pos_indexes:
                self.gripper_joint_idx = robot._ref_gripper_joint_pos_indexes["right"][0]
            elif hasattr(robot, "gripper_joints") and "right" in robot.gripper_joints and len(robot.gripper_joints["right"]) > 0:
                self.gripper_joint_idx = env.sim.model.get_joint_qpos_addr(robot.gripper_joints["right"][0])
            else:
                self.gripper_joint_idx = 5
        else:
            self.gripper_joint_idx = 5

        self.bounds = [
            (-1.9199, 1.9199),  # J0: pan
            (-0.5, 1.5),        # J1: lift
            (-1.5, 1.5),        # J2: elbow flex (expanded from -0.5 to allow forward reach)
            (-1.2, 1.6),        # J3: wrist flex (expanded from -0.2 to allow full downward flex)
            (-2.7, 2.8),        # J4: wrist roll
        ]
        self.cached_waypoints: List[np.ndarray] = []
        self.cached_target_xy: Optional[Tuple[float, float]] = None
        self.cached_target_yaw: float = 0.0
        self.cached_grasp_z: float = self.ELEVATION_GRASP_CUBE
        self.grasp_jaw_offset_m: float = CONFIG.GRASP_JAW_OFFSET_M
        self.ik_pitch_target: float = CONFIG.IK_PITCH_TARGET_RAD
        self.grasp_preshape_steps: int = CONFIG.GRASP_PRESHAPE_CLOSE_STEPS
        self.last_site_xy: Optional[Tuple[float, float]] = None  # grip_site XY target of the last vertical path
        # Last gripper command sent (+1 open, -1 close, 0 hold). The planner's idle loop keeps sending it
        # between decisions, so a pre-shaped jaw stays pre-shaped while the VLM thinks (log.md Ch. 53).
        self.last_gripper_cmd: float = self.GRIPPER_OPEN
        self.cached_site_xy: Optional[Tuple[float, float]] = None
        self._ik_data = None  # Dedicated MjData copy for thread-safe IK without sim state mutation

    def get_eef_position(self) -> np.ndarray:
        """Returns current end-effector position [X, Y, Z] from forward kinematics."""
        return self.env.sim.data.site_xpos[self.site_id].copy()

    def get_gripper_load(self) -> float:
        """Gripper actuator effort (N*m); the simulated analogue of the STS3215's reported servo load."""
        if not hasattr(self, "_gripper_act_id"):
            m = self.env.sim.model._model
            self._gripper_act_id = next(
                i for i in range(m.nu) if "gripper" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "")
            )
        return float(self.env.sim.data._data.actuator_force[self._gripper_act_id])

    def is_holding(self) -> bool:
        """
        True if the jaws are closed on an object. Uses servo load, not angle: the pen lets the jaws
        reach -0.173 rad vs -0.175 rad when empty, too close to separate, but a blocked jaw keeps a load
        (pen ~0.9-1.1, cube/can 3.35 N*m) while an empty one settles at ~0.015 N*m.
        """
        return (abs(self.get_gripper_load()) >= CONFIG.GRIPPER_HOLD_LOAD_MIN
                and self.get_gripper_qpos() < CONFIG.GRIPPER_OPEN_THRESHOLD)

    def get_gripper_qpos(self) -> float:
        """Returns current gripper servo joint angle."""
        return float(self.env.sim.data.qpos[self.gripper_joint_idx])

    def step_action(self, arm_qpos: np.ndarray, gripper_cmd: float):
        """Sends an action vector matching env.action_dim to the environment and renders."""
        action = np.zeros(self.env.action_dim)
        action[:5] = arm_qpos[:5]
        action[5] = gripper_cmd
        self.last_gripper_cmd = float(gripper_cmd)
        obs, reward, done, info = self.env.step(action)
        if hasattr(self.env, "render") and getattr(self.env, "has_renderer", False):
            self.env.render()
        return obs

    def solve_ik_step(
        self,
        target_xyz: np.ndarray,
        q_init: np.ndarray,
        pitch_target: Optional[float] = None,
        target_yaw: float = 0.0,
    ) -> np.ndarray:
        """
        Solves IK for target_xyz without mutating active simulation state (Issue 5).
        Evaluates forward kinematics on an isolated MjData copy.
        Maintains true vertical overhand pitch (sum(q[1:4]) == pi/2 = 1.5708 rad).
        For oriented grasp (target_yaw != 0), aligns Joint 4 (wrist_roll)
        such that gripper jaws clamp perpendicular to the object's long axis.
        """
        if pitch_target is None:
            pitch_target = self.ik_pitch_target
        if self._ik_data is None:
            self._ik_data = mujoco.MjData(self.env.sim.model._model)
        mujoco.mj_copyData(self._ik_data, self.env.sim.model._model, self.env.sim.data._data)

        use_oriented = abs(target_yaw) > 1e-4
        if use_oriented:
            # Clamping jaws must align with normal to long axis
            yaw_clamp = target_yaw + np.pi / 2.0
            clamp_axis = np.array([np.cos(yaw_clamp), np.sin(yaw_clamp), 0.0])

        model_ptr = self.env.sim.model._model

        def loss(q):
            self._ik_data.qpos[self.arm_joints] = q
            mujoco.mj_forward(model_ptr, self._ik_data)
            pos = self._ik_data.site_xpos[self.site_id]
            mat = self._ik_data.site_xmat[self.site_id].reshape(3, 3)
            jaw_dir = mat[:, 0]
            pos_err = np.sum((pos - target_xyz)**2)
            pitch_err = (np.sum(q[1:4]) - pitch_target)**2

            if use_oriented:
                # Parallel jaw symmetry: |jaw_dir . clamp_axis| == 1.0
                dot = np.dot(jaw_dir[:2], clamp_axis[:2])
                yaw_err = (1.0 - abs(dot))**2
            else:
                yaw_err = (jaw_dir[0])**2 + (jaw_dir[1] - 1.0)**2

            return 20000.0 * pos_err + 10.0 * pitch_err + 50.0 * yaw_err

        res = minimize(
            loss,
            x0=q_init,
            bounds=self.bounds,
            method="L-BFGS-B",
            options={"maxiter": 60, "ftol": 1e-6},
        )
        return res.x

    def compute_vertical_waypoints(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float = 0.0,
        grasp_z: float = 0.875,
        n_steps: int = 8,
        z_top: Optional[float] = None,
        jaw_offset: Optional[float] = None,
    ) -> List[np.ndarray]:
        """
        Computes consistent vertical joint waypoint trajectory from z_top (default: hover 0.960m)
        down to grasp_z with sub-millimeter Cartesian tracking accuracy and oriented wrist roll.
        """
        if z_top is None:
            z_top = self.ELEVATION_HOVER
        dx = target_xy[0] - (-0.52)
        dy = target_xy[1] - 0.0
        pan_est = -np.arctan2(dy, dx)

        if abs(target_yaw) > 1e-4:
            yaw_clamp = target_yaw + np.pi / 2.0
            roll_est = 1.5708 + pan_est + (yaw_clamp - np.pi / 2.0)
            while roll_est > 2.0:
                roll_est -= np.pi
            while roll_est < -2.0:
                roll_est += np.pi
        else:
            roll_est = 1.5708 + pan_est

        q_seed = np.array([pan_est, 0.4, 0.6, 1.0, roll_est])

        # The SO-101 jaws are asymmetric: the fixed jaw's inner face sits only ~24 mm from grip_site
        # while the open moving jaw swings fully clear. Shift the site away from the fixed jaw (along the
        # jaw axis of the solved wrist orientation) so the object sits centered in the usable gap.
        site_xy = np.array(target_xy, dtype=float)
        offset = float(self.grasp_jaw_offset_m if jaw_offset is None else jaw_offset)
        if abs(offset) > 1e-6:
            q_probe = self.solve_ik_step(np.array([site_xy[0], site_xy[1], z_top]), q_seed, target_yaw=target_yaw)
            jaw_x = self.jaw_axis_xy(q_probe)
            site_xy = site_xy - offset * jaw_x
        self.last_site_xy = (float(site_xy[0]), float(site_xy[1]))

        z_levels = np.linspace(z_top, grasp_z, n_steps + 1)
        q_traj = []
        curr_q = q_seed
        for z in z_levels:
            curr_q = self.solve_ik_step(
                np.array([site_xy[0], site_xy[1], z]),
                curr_q,
                target_yaw=target_yaw,
            )
            q_traj.append(curr_q)
        return q_traj

    def jaw_axis_xy(self, q: np.ndarray) -> np.ndarray:
        """Unit horizontal direction from the fixed jaw toward the moving jaw (grip_site +x) at arm pose q."""
        if self._ik_data is None:
            self._ik_data = mujoco.MjData(self.env.sim.model._model)
            mujoco.mj_copyData(self._ik_data, self.env.sim.model._model, self.env.sim.data._data)
        self._ik_data.qpos[self.arm_joints] = q
        mujoco.mj_kinematics(self.env.sim.model._model, self._ik_data)
        x_axis = self._ik_data.site_xmat[self.site_id].reshape(3, 3)[:, 0]
        v = np.array([x_axis[0], x_axis[1]])
        return v / (np.linalg.norm(v) + 1e-9)

    def move_to_q(self, target_q: np.ndarray, gripper_cmd: float, trajectory_steps: int = 25, settle_steps: int = 15):
        """Smoothly interpolates arm to target_q using cosine S-curve."""
        q_start = self.env.sim.data.qpos[self.arm_joints].copy()
        for s in range(1, trajectory_steps + 1):
            alpha = s / float(trajectory_steps)
            s_curve = 0.5 * (1.0 - np.cos(np.pi * alpha))
            q_des = (1.0 - s_curve) * q_start + s_curve * target_q
            self.step_action(q_des, gripper_cmd)
        for _ in range(settle_steps):
            self.step_action(target_q, gripper_cmd)

    def forget_target(self):
        """Drops every cached grounding and path, so the next APPROACH locates the object again."""
        self.cached_target_xy = None
        self.cached_site_xy = None
        self.cached_waypoints = []
        self.cached_place_waypoints = []
        self.vision.clear_cache()

    def park(self):
        """Parks arm in safe clearance pose to open unobstructed overhead camera view."""
        self.move_to_q(self.Q_PARK, gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=20, settle_steps=8)

    def step_cartesian_delta(
        self,
        delta_xyz: np.ndarray,
        gripper_cmd: float,
        trajectory_steps: int = 12,
        settle_steps: int = 5,
    ) -> Dict[str, Any]:
        """
        Executes a continuous Cartesian displacement delta [dx, dy, dz]
        with workspace safety clamping and overhand cradle IK.
        """
        curr_pos = self.get_eef_position()
        target_xyz = curr_pos + np.array(delta_xyz, dtype=float)

        # Enforce physical workspace bounds
        target_xyz[0] = float(np.clip(target_xyz[0], -0.45, -0.18))
        target_xyz[1] = float(np.clip(target_xyz[1], -0.27, 0.27))  # covers the 55 deg reach sector (config.py)
        target_xyz[2] = float(np.clip(target_xyz[2], self.ELEVATION_GRASP_PEN, 1.05))

        curr_q = self.env.sim.data.qpos[self.arm_joints].copy()
        q_target = self.solve_ik_step(target_xyz, curr_q, target_yaw=self.cached_target_yaw)

        self.move_to_q(q_target, gripper_cmd=gripper_cmd, trajectory_steps=trajectory_steps, settle_steps=settle_steps)
        new_pos = self.get_eef_position()

        return {
            "success": True,
            "target_pos": target_xyz.tolist(),
            "final_pos": new_pos.tolist(),
            "delta_executed": (new_pos - curr_pos).tolist(),
            "gripper_qpos": self.get_gripper_qpos(),
        }

    # --------------------------------------------------------------------------
    # The 6 Concrete Motion Primitives
    # --------------------------------------------------------------------------

    def approach_pre_grasp(
        self,
        target_xy: Optional[Tuple[float, float]] = None,
        target_yaw: Optional[float] = None,
        target_color: str = "red",
        max_steps: int = 60,
    ) -> Dict[str, Any]:
        """
        Primitive 1: APPROACH_PRE_GRASP
        Parks to clear overhead camera, visually locates target position and yaw orientation,
        and moves arm to hover 14cm directly above it with jaws oriented for grasp.
        """
        # Defensive argument handling if target_color is passed as first positional argument
        if isinstance(target_xy, str):
            target_color = target_xy
            target_xy = None
        # Always park first to guarantee completely unobstructed overhead camera view
        self.park()

        if target_xy is None:
            # Re-use cached grounding if already acquired for the same target
            if self.cached_target_xy is not None and getattr(self, "cached_target_color", None) == target_color:
                target_xy = self.cached_target_xy
                if target_yaw is None:
                    target_yaw = self.cached_target_yaw
            else:
                top_arr = self.env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
                loc = self.vision.locate_target(top_arr, target_color)
                if loc is None:
                    return {
                        "success": False,
                        "primitive": "APPROACH_PRE_GRASP",
                        "error": f"Target '{target_color}' not detected in overhead view",
                    }
                target_xy = (loc[0], loc[1])
                if target_yaw is None:
                    target_yaw = loc[2]

        if target_yaw is None:
            target_yaw = 0.0

        # Determine target grasp height based on object geometry
        t_lower = target_color.lower()
        if "pen" in t_lower or "yellow" in t_lower:
            grasp_z = self.ELEVATION_GRASP_PEN
        elif "can" in t_lower or "soda" in t_lower or "coke" in t_lower:
            grasp_z = self.ELEVATION_GRASP_CAN
        else:
            grasp_z = self.ELEVATION_GRASP_CUBE

        self.cached_target_color = target_color
        self.cached_target_xy = target_xy
        self.cached_target_yaw = target_yaw
        self.cached_grasp_z = grasp_z
        print(f"[Controller] Grounded target '{target_color}' at X={target_xy[0]:.4f}m, Y={target_xy[1]:.4f}m, Yaw={np.degrees(target_yaw):+.1f}° (Grasp Z={grasp_z:.3f}m)")

        # Compute vertical waypoint path with oriented roll
        self.cached_waypoints = self.compute_vertical_waypoints(
            target_xy,
            target_yaw=target_yaw,
            grasp_z=grasp_z,
            n_steps=8,
        )
        self.cached_site_xy = self.last_site_xy  # grip_site target (object center shifted by the jaw offset)
        q_hover = self.cached_waypoints[0]

        # Smooth S-curve motion to hover position
        self.move_to_q(q_hover, gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=30, settle_steps=15)
        pos_hover = self.get_eef_position()
        err_xy = np.linalg.norm(pos_hover[:2] - np.array(self.cached_site_xy))

        reached = err_xy < 0.015 and abs(pos_hover[2] - self.ELEVATION_HOVER) < 0.020
        return {
            "success": reached,
            "primitive": "APPROACH_PRE_GRASP",
            "target_xy": list(target_xy),
            "target_yaw_deg": float(np.degrees(target_yaw)),
            "eef_pos": pos_hover.tolist(),
            "err_xy_mm": float(err_xy * 1000.0),
        }

    def descend_to_object(self, max_steps: int = 80) -> Dict[str, Any]:
        """
        Primitive 2: DESCEND_TO_OBJECT
        Moves purely vertically down along calibrated Cartesian waypoints to surround the object.
        Tightened tolerance to 20mm (Issue 2).
        """
        if not self.cached_waypoints:
            curr_pos = self.get_eef_position()
            target_xy = (float(curr_pos[0]), float(curr_pos[1]))
            self.cached_waypoints = self.compute_vertical_waypoints(
                target_xy,
                target_yaw=self.cached_target_yaw,
                grasp_z=self.cached_grasp_z,
                n_steps=8,
                jaw_offset=0.0,  # path from the current site position: no extra jaw offset
            )

        grasp_z = self.cached_grasp_z
        # Track the grip_site target (object center shifted by the jaw offset), not the object center itself
        target_xy = self.cached_site_xy or self.cached_target_xy or (float(self.get_eef_position()[0]), float(self.get_eef_position()[1]))
        print(f"[Controller] Descending vertically to grasp level Z={grasp_z:.3f}m...")

        # Pre-shape: the SO-101 moving jaw swings on a hinge. Fully open (1.745 rad) it sits high and
        # sweeps down over the object's top edge when closing. Partially closing it at hover (each
        # close command lowers the servo target by ~0.19 rad; 0 = hold) brings the jaw down beside
        # the object so the final close only travels a few degrees onto the side face.
        jaw_cmd = self.GRIPPER_OPEN
        if self.grasp_preshape_steps > 0:
            for _ in range(self.grasp_preshape_steps):
                self.step_action(self.cached_waypoints[0], gripper_cmd=self.GRIPPER_CLOSE)
            for _ in range(10):
                self.step_action(self.cached_waypoints[0], gripper_cmd=0.0)
            jaw_cmd = 0.0

        # Step through intermediate waypoints down to grasp
        intermediate_steps = CONFIG.DESCEND_INTERMEDIATE_STEPS
        for wp in self.cached_waypoints[1:]:
            for _ in range(intermediate_steps):
                self.step_action(wp, gripper_cmd=jaw_cmd)

        # Settle firmly at final grasp waypoint
        q_grasp = self.cached_waypoints[-1]
        for _ in range(CONFIG.DESCEND_FINAL_SETTLE_STEPS):
            self.step_action(q_grasp, gripper_cmd=jaw_cmd)

        actual_pos = self.get_eef_position()
        terminal_xy_err = float(np.linalg.norm(actual_pos[:2] - np.array(target_xy)))

        # Closed-loop steady-state offset compensation to achieve sub-millimeter grasp alignment
        if terminal_xy_err > CONFIG.DESCENT_CORRECTION_THRESHOLD_M:
            delta = np.array(target_xy) - actual_pos[:2]
            target_corrected = np.array([target_xy[0] + delta[0], target_xy[1] + delta[1], grasp_z])
            q_corrected = self.solve_ik_step(
                target_corrected,
                self.env.sim.data.qpos[self.arm_joints],
                target_yaw=self.cached_target_yaw,
            )
            self.move_to_q(q_corrected, gripper_cmd=jaw_cmd, trajectory_steps=12, settle_steps=10)
            actual_pos = self.get_eef_position()
            terminal_xy_err = float(np.linalg.norm(actual_pos[:2] - np.array(target_xy)))

        print(f"[Controller] Descent reached: Z={actual_pos[2]:.3f}m (Target: {grasp_z:.3f}m), XY error = {terminal_xy_err * 1000.0:.1f}mm")

        # Tightened success threshold from 65mm down to 20mm (Issue 2)
        reached = (abs(actual_pos[2] - grasp_z) <= CONFIG.DESCENT_TOLERANCE_M) and (terminal_xy_err <= CONFIG.ALIGN_TOLERANCE_M)
        return {
            "success": reached,
            "primitive": "DESCEND_TO_OBJECT",
            "final_eef_z": float(actual_pos[2]),
            "eef_pos": actual_pos.tolist(),
            "terminal_xy_err_mm": float(terminal_xy_err * 1000.0),
        }

    def grasp_object(self, clamp_steps: int = 35) -> Dict[str, Any]:
        """
        Primitive 3: GRASP_OBJECT
        Holds position at grasp elevation and clamps gripper jaws firmly around the object.
        """
        q_grasp = self.cached_waypoints[-1] if self.cached_waypoints else self.env.sim.data.qpos[self.arm_joints].copy()
        print("[Controller] Clamping gripper jaws...")

        for _ in range(clamp_steps):
            self.step_action(q_grasp, gripper_cmd=self.GRIPPER_CLOSE)

        final_grip = self.get_gripper_qpos()
        # Servo joint angle: clamped on 4cm cube is ~ 0.25 to 0.45; clamped on thin pen is ~ -0.167 to -0.171; empty closed is <= -0.174
        grasped = self.is_holding()
        print(f"[Controller] Grasp completed. Servo angle {final_grip:.3f}, load {self.get_gripper_load():+.2f} N*m (Object clamped: {grasped})")

        return {
            "success": grasped,
            "primitive": "GRASP_OBJECT",
            "gripper_qpos": final_grip,
            "gripper_load": self.get_gripper_load(),
            "grasped": grasped,
        }

    def lift_object(self, max_steps: int = 50) -> Dict[str, Any]:
        """
        Primitive 4: LIFT_OBJECT
        Elevates arm vertically up to secure clearance height (Z >= 0.950m, >50mm lift delta)
        using smooth cosine S-curve interpolation to maintain continuous firm clamp
        without jerky waypoint transitions or acceleration slip.
        """
        if not self.cached_waypoints:
            curr_pos = self.get_eef_position()
            target_xy = (float(curr_pos[0]), float(curr_pos[1]))
            self.cached_waypoints = self.compute_vertical_waypoints(
                target_xy,
                target_yaw=self.cached_target_yaw,
                grasp_z=self.cached_grasp_z,
                n_steps=8,
                jaw_offset=0.0,  # path from the current site position: no extra jaw offset
            )

        # Lift target pose is waypoint 0 (Hover clearance, Z ~ 0.960m)
        q_lift_target = self.cached_waypoints[0]
        print(f"[Controller] Lifting object vertically with smooth S-curve to Z ~ {self.ELEVATION_HOVER:.3f}m (>50mm lift)...")

        # Smooth cosine S-curve interpolation up to hover height
        self.move_to_q(
            q_lift_target,
            gripper_cmd=self.GRIPPER_CLOSE,
            trajectory_steps=CONFIG.TRAJECTORY_STEPS_MOVE,
            settle_steps=CONFIG.SETTLE_STEPS_MOVE,
        )

        pos_lift = self.get_eef_position()
        grip_q = self.get_gripper_qpos()
        lifted = (pos_lift[2] >= CONFIG.ELEVATION_LIFT_MIN) and self.is_holding()

        return {
            "success": lifted,
            "primitive": "LIFT_OBJECT",
            "final_eef_z": float(pos_lift[2]),
            "gripper_qpos": grip_q,
            "eef_pos": pos_lift.tolist(),
        }

    def hold_stable(self, hold_steps: int = 15) -> Dict[str, Any]:
        """
        Primitive 5: HOLD_STABLE
        Maintains current elevated pose and holds object aloft in mid-air with firm grip.
        """
        q_hold = self.env.sim.data.qpos[self.arm_joints].copy()
        print("[Controller] Holding stable elevated pose...")

        for _ in range(hold_steps):
            self.step_action(q_hold, gripper_cmd=self.GRIPPER_CLOSE)

        pos = self.get_eef_position()
        grip_q = self.get_gripper_qpos()
        held = (pos[2] >= CONFIG.ELEVATION_LIFT_MIN) and self.is_holding()

        return {
            "success": held,
            "primitive": "HOLD_STABLE",
            "eef_pos": pos.tolist(),
            "gripper_qpos": grip_q,
        }

    def recovery_reopen(self, max_steps: int = 25) -> Dict[str, Any]:
        """
        Primitive 6: RECOVERY_REOPEN
        Opens gripper jaws and elevates arm to safe clearance hover elevation.
        """
        print("[Controller] Executing recovery reopen: opening jaws & clearing elevation...")
        q_hover = self.cached_waypoints[0] if self.cached_waypoints else self.Q_PARK
        self.move_to_q(q_hover, gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=20, settle_steps=8)
        # The object was dropped, knocked or never grasped, so it may have moved: the next APPROACH
        # must locate it again instead of returning to the old spot (log.md Ch. 52)
        self.forget_target()

        return {
            "success": True,
            "primitive": "RECOVERY_REOPEN",
            "eef_pos": self.get_eef_position().tolist(),
            "gripper_qpos": self.get_gripper_qpos(),
        }

    # --------------------------------------------------------------------------
    # Placement Skills (PLACE = TRANSPORT -> LOWER -> RELEASE)
    # --------------------------------------------------------------------------

    def transport_to(self, place_xy: Tuple[float, float]) -> Dict[str, Any]:
        """
        TRANSPORT: carries the held object at ELEVATION_CARRY to directly above place_xy.
        Rises vertically first so the held object clears neighbouring objects, then moves across.
        Caches the vertical place path for LOWER.
        """
        curr_q = self.env.sim.data.qpos[self.arm_joints].copy()
        curr_pos = self.get_eef_position()
        carry_z = CONFIG.ELEVATION_CARRY
        release_z = self.cached_grasp_z + CONFIG.PLACE_RELEASE_CLEARANCE_M

        # 1. Vertical rise to carry height above the current position
        q_rise = self.solve_ik_step(np.array([curr_pos[0], curr_pos[1], carry_z]), curr_q, target_yaw=self.cached_target_yaw)
        self.move_to_q(q_rise, gripper_cmd=self.GRIPPER_CLOSE, trajectory_steps=15, settle_steps=5)

        # 2. Vertical place path at the destination (carry height -> release height)
        self.cached_place_xy = (float(place_xy[0]), float(place_xy[1]))
        self.cached_place_waypoints = self.compute_vertical_waypoints(
            self.cached_place_xy,
            target_yaw=self.cached_target_yaw,
            grasp_z=release_z,
            n_steps=8,
            z_top=carry_z,
        )
        print(f"[Controller] Transporting held object to X={place_xy[0]:.3f}m, Y={place_xy[1]:.3f}m at Z={carry_z:.3f}m...")
        self.move_to_q(self.cached_place_waypoints[0], gripper_cmd=self.GRIPPER_CLOSE, trajectory_steps=40, settle_steps=15)

        pos = self.get_eef_position()
        grip_q = self.get_gripper_qpos()
        err_xy = float(np.linalg.norm(pos[:2] - np.array(self.cached_place_xy)))
        still_held = self.is_holding()
        return {
            "success": err_xy < CONFIG.ALIGN_TOLERANCE_M and still_held,
            "primitive": "TRANSPORT",
            "eef_pos": pos.tolist(),
            "err_xy_mm": err_xy * 1000.0,
            "gripper_qpos": grip_q,
            "still_held": still_held,
        }

    def lower_to_place(self) -> Dict[str, Any]:
        """LOWER: descends vertically along the cached place path until the held object touches the table."""
        if not getattr(self, "cached_place_waypoints", None):
            return {"success": False, "primitive": "LOWER", "error": "no place path cached (run TRANSPORT first)"}
        print("[Controller] Lowering held object onto the table...")
        for wp in self.cached_place_waypoints[1:]:
            for _ in range(CONFIG.DESCEND_INTERMEDIATE_STEPS):
                self.step_action(wp, gripper_cmd=self.GRIPPER_CLOSE)
        for _ in range(CONFIG.DESCEND_FINAL_SETTLE_STEPS):
            self.step_action(self.cached_place_waypoints[-1], gripper_cmd=self.GRIPPER_CLOSE)

        pos = self.get_eef_position()
        grip_q = self.get_gripper_qpos()
        release_z = self.cached_grasp_z + CONFIG.PLACE_RELEASE_CLEARANCE_M
        err_xy = float(np.linalg.norm(pos[:2] - np.array(self.cached_place_xy)))
        still_held = self.is_holding()
        reached = abs(pos[2] - release_z) <= CONFIG.DESCENT_TOLERANCE_M and err_xy <= CONFIG.ALIGN_TOLERANCE_M
        return {
            "success": reached and still_held,
            "primitive": "LOWER",
            "eef_pos": pos.tolist(),
            "final_eef_z": float(pos[2]),
            "err_xy_mm": err_xy * 1000.0,
            "still_held": still_held,
        }

    def release_object(self, target_color: str) -> Dict[str, Any]:
        """
        RELEASE: opens the jaws, rises straight up, parks, then re-locates the placed object in the
        overhead view to verify it landed at the placement point (no simulator ground truth).
        """
        q_release = (
            self.cached_place_waypoints[-1]
            if getattr(self, "cached_place_waypoints", None)
            else self.env.sim.data.qpos[self.arm_joints].copy()
        )
        print("[Controller] Releasing object...")
        for _ in range(CONFIG.CLAMP_STEPS_GRASP):
            self.step_action(q_release, gripper_cmd=self.GRIPPER_OPEN)
        if getattr(self, "cached_place_waypoints", None):
            self.move_to_q(self.cached_place_waypoints[0], gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=15, settle_steps=5)
        self.park()

        # Visual verification of the placed object's final location
        self.vision.clear_cache()
        top_arr = self.env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
        loc = self.vision.locate_target(top_arr, target_color, use_cache=False)
        place_xy = getattr(self, "cached_place_xy", None)
        placed_err = None
        if loc is not None and place_xy is not None:
            placed_err = float(np.linalg.norm(np.array(loc[:2]) - np.array(place_xy)))
            print(f"[Controller] Placed '{target_color}' detected at X={loc[0]:.3f}m, Y={loc[1]:.3f}m "
                  f"({placed_err * 1000:.1f} mm from placement point)")
        else:
            print(f"[Controller] Could not re-locate '{target_color}' after release.")

        # Arm is free again: forget the grasp-specific caches
        self.cached_waypoints = []
        self.cached_place_waypoints = []
        self.cached_target_xy = None
        self.cached_site_xy = None
        grip_q = self.get_gripper_qpos()
        return {
            "success": placed_err is not None and placed_err <= CONFIG.PLACE_TOLERANCE_M,
            "primitive": "RELEASE",
            "placed_xy": list(loc[:2]) if loc is not None else None,
            "placed_err_mm": placed_err * 1000.0 if placed_err is not None else None,
            "gripper_qpos": grip_q,
        }

    # --------------------------------------------------------------------------
    # Plan-Step Dispatcher (multi-task)
    # --------------------------------------------------------------------------

    def execute_step(self, step, object_poses: Dict[str, Tuple[float, float, float]], color_of) -> Dict[str, Any]:
        """
        Executes one task_plan.Step.
          step:         task_plan.Step (kind, obj, place_xy, ...)
          object_poses: {object_name: (x, y, yaw)} grounded from the overhead camera at planning time
          color_of:     callable object_name -> perception color key (e.g. "red_cube" -> "red")
        """
        t0 = time.time()
        color = color_of(step.obj)
        kind = step.kind
        if kind == "APPROACH":
            pose = object_poses.get(step.obj)
            if pose is not None:
                res = self.approach_pre_grasp(target_xy=(pose[0], pose[1]), target_yaw=pose[2], target_color=color)
            else:
                res = self.approach_pre_grasp(target_color=color)
        elif kind == "DESCEND":
            res = self.descend_to_object()
        elif kind == "GRASP":
            res = self.grasp_object()
        elif kind == "LIFT":
            res = self.lift_object()
        elif kind == "TRANSPORT":
            res = self.transport_to(step.place_xy)
        elif kind == "LOWER":
            res = self.lower_to_place()
        elif kind == "RELEASE":
            res = self.release_object(color)
        elif kind == "DONE":
            res = self.hold_stable() if step.final_skill == "PICK" else {"success": True, "primitive": "DONE"}
        else:
            res = {"success": False, "error": f"Unknown step kind '{kind}'"}
        res["execution_time_s"] = float(time.time() - t0)
        return res

    # --------------------------------------------------------------------------
    # High-Level Dispatcher
    # --------------------------------------------------------------------------

    def execute_primitive(
        self,
        primitive_name: str,
        target_color: str = "red",
        target_xy: Optional[Tuple[float, float]] = None,
        target_yaw: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Dispatches and executes the winning primitive selected by the VLA system.
        """
        name = primitive_name.upper().strip()
        t0 = time.time()

        if name == "APPROACH_PRE_GRASP":
            res = self.approach_pre_grasp(target_xy=target_xy, target_yaw=target_yaw, target_color=target_color)
        elif name == "DESCEND_TO_OBJECT":
            res = self.descend_to_object()
        elif name == "GRASP_OBJECT":
            res = self.grasp_object()
        elif name == "LIFT_OBJECT":
            res = self.lift_object()
        elif name == "HOLD_STABLE":
            res = self.hold_stable()
        elif name == "RECOVERY_REOPEN":
            res = self.recovery_reopen()
        else:
            res = {"success": False, "error": f"Unknown primitive name '{primitive_name}'"}

        # recovery_reopen() itself drops the cached target (forget_target), for every caller
        res["execution_time_s"] = float(time.time() - t0)
        return res
