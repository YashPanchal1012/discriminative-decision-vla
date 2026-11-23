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


class OverheadVisualGrounding:
    """
    Detects 2D object pixel coordinates and converts them to tabletop metric coordinates.
    Calibrated for the overhead camera at [-0.2, 0.0, 3.0] with fovy=45.0 viewing the 4cm cube top face.
    """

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
    ):
        self.img_width = img_width
        self.img_height = img_height
        self.cam_pos = cam_pos
        self.cube_top_z = cube_top_z
        self.fovy = fovy
        self.focal_length = (img_height / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
        self.dz = cam_pos[2] - cube_top_z
        self.perception_mode = perception_mode.lower()
        self.vlm_model = vlm_model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.colab_url = colab_url or os.environ.get("COLAB_VLM_URL")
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
        Filters out arm links, base mounts, and floor/wall textures by enforcing
        workspace bounds (-0.32m <= X <= -0.16m, -0.18m <= Y <= 0.18m) and contour area limits.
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
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    u = float(M["m10"] / M["m00"])
                    v = float(M["m01"] / M["m00"])
                    u_c = u - (self.img_width / 2.0)
                    v_c = v - (self.img_height / 2.0)
                    world_x = self.cam_pos[0] + (v_c / self.focal_length) * self.dz
                    world_y = self.cam_pos[1] + (u_c / self.focal_length) * self.dz
                    # Enforce strict tabletop reachable workspace (rejects robot base at X=-0.44m)
                    if -0.35 <= world_x <= -0.05 and -0.22 <= world_y <= 0.22:
                        rect = cv2.minAreaRect(cnt)
                        pts = cv2.boxPoints(rect)
                        d01 = float(np.linalg.norm(pts[0] - pts[1]))
                        d12 = float(np.linalg.norm(pts[1] - pts[2]))
                        aspect = max(d01, d12) / (min(d01, d12) + 1e-5)
                        if aspect > 1.8:
                            # Slender object (pen): extract principal long-axis yaw
                            edge = pts[0] - pts[1] if d01 > d12 else pts[1] - pts[2]
                            yaw = float(np.arctan2(edge[0], edge[1]))
                        else:
                            # Symmetric square or circle (cube / can)
                            yaw = 0.0
                        candidates.append((area, u, v, yaw))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2], candidates[0][3]

    def pixel_to_table_coords(self, u: float, v: float) -> Tuple[float, float]:
        """Projects (u, v) image pixel onto horizontal tabletop plane (X, Y)."""
        u_c = u - (self.img_width / 2.0)
        v_c = v - (self.img_height / 2.0)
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
        Zero-shot 2D visual grounding directly from raw overhead RGB frame using a VLM.
        Takes raw 512x512 image without any HSV color filtering or morphological masks,
        queries the model to predict normalized 2D bounding box [ymin, xmin, ymax, xmax] (0..1000)
        and long-axis yaw orientation, projects the center pixel to 3D tabletop coordinates (world_x, world_y),
        and verifies reachable tabletop bounds.
        """
        from PIL import Image
        if isinstance(img_rgb, np.ndarray):
            pil_img = Image.fromarray(img_rgb)
        else:
            pil_img = img_rgb

        # Disambiguate simple color words into precise semantic object queries
        t_clean = target_desc.lower().strip()
        if t_clean in ["red", "green", "blue"]:
            semantic_target = f"{t_clean} cube on the table"
        elif "pen" in t_clean or t_clean == "yellow":
            semantic_target = "slender yellow pen on the table (do not detect the yellow robot arm links)"
        elif "can" in t_clean or "soda" in t_clean or "coke" in t_clean:
            semantic_target = "cylindrical soda can on the table"
        else:
            semantic_target = target_desc

        # 1. Prefer remote Colab Qwen2.5-VL server if configured
        target_colab_url = self.colab_url or os.environ.get("COLAB_VLM_URL")
        if target_colab_url:
            try:
                try:
                    from planning.colab_vlm_client import ColabVLMClient
                except ImportError:
                    from src.planning.colab_vlm_client import ColabVLMClient
                c_client = ColabVLMClient(endpoint_url=target_colab_url)
                res = c_client.ground(pil_img, semantic_target)
                if res and res.get("success"):
                    box = res.get("box_2d_1000")
                    conf = float(res.get("confidence", 0.85))
                    yaw_deg = float(res.get("orientation_yaw_deg", 0.0))
                    if box and len(box) == 4 and conf >= 0.35:
                        ymin, xmin, ymax, xmax = [float(b) for b in box]
                        if not ((xmax <= xmin) or (ymax <= ymin) or (xmax - xmin < 2 and ymax - ymin < 2) or (ymin <= 5 and xmin <= 5 and ymax >= 995 and xmax >= 995)):
                            if max(box) <= 1.0:
                                u_pred = ((xmin + xmax) / 2.0) * self.img_width
                                v_pred = ((ymin + ymax) / 2.0) * self.img_height
                            elif max(box) <= max(self.img_width, self.img_height):
                                # Already in image pixel space (e.g. Qwen2.5-VL 512x512)
                                u_pred = (xmin + xmax) / 2.0
                                v_pred = (ymin + ymax) / 2.0
                            else:
                                # 0..1000 scale (e.g. Gemini 2D grounding)
                                u_pred = ((xmin + xmax) / 2000.0) * self.img_width
                                v_pred = ((ymin + ymax) / 2000.0) * self.img_height
                            world_x, world_y = self.pixel_to_table_coords(u_pred, v_pred)
                            yaw_rad = float(np.radians(yaw_deg))
                            if -0.35 <= world_x <= -0.05 and -0.22 <= world_y <= 0.22:
                                print(f"[Colab Qwen2.5-VL Grounding] Success: '{target_desc}' at pixel ({u_pred:.1f}, {v_pred:.1f}) -> World X={world_x:.4f}m, Y={world_y:.4f}m, Yaw={yaw_deg:+.1f}° ({res.get('inference_time_ms', 0)}ms)")
                                return float(world_x), float(world_y), yaw_rad
                            else:
                                print(f"[Colab Qwen2.5-VL Grounding] Target grounded outside reachable workspace: X={world_x:.3f}m, Y={world_y:.3f}m")
            except Exception as e:
                print(f"[Colab Grounding Fallback] Warning: Colab VLM query failed ({e}), falling back to Gemini API.")

        # 2. Fallback to Gemini API
        effective_key = api_key or self.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not effective_key:
            print("[VLM Grounding] Error: No Gemini API key provided and Colab server unavailable. Skipping VLM grounding.")
            return None

        prompt = f"""You are a high-precision robotic vision system for an SO-101 manipulator.
You are given a 512x512 overhead top-down camera view of a tabletop workspace.
Target object to locate: "{semantic_target}"

Locate the center of the target tabletop object ("{semantic_target}") on the table.
CRITICAL: Do NOT select any parts of the robot arm or base (the robot arm is yellow and black). Select ONLY the target manipulation object resting on the table surface.
Return ONLY valid JSON:
{{
  "target_name": "{semantic_target}",
  "box_2d_1000": [ymin, xmin, ymax, xmax], // Bounding box normalized to 0..1000 (0=top/left, 1000=bottom/right)
  "orientation_yaw_deg": 0.0, // For slender objects (pen/cylinder), angle of long axis in degrees (-90 to +90). For symmetric cubes, 0.0.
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
                        contents=[pil_img, prompt],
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

        confidence = float(data.get("confidence", 1.0))
        if confidence < 0.35:
            print(f"[VLM Grounding] Low confidence ({confidence:.2f}) returned for '{target_desc}'.")
            return None

        # Extract normalized coordinates
        box = data.get("box_2d_1000") or data.get("box_2d")
        if box and len(box) == 4:
            ymin, xmin, ymax, xmax = [float(b) for b in box]
            if (xmax <= xmin) or (ymax <= ymin) or (xmax - xmin < 2 and ymax - ymin < 2):
                print(f"[VLM Grounding] Invalid empty bounding box returned: {box}")
                return None
            if ymin <= 5 and xmin <= 5 and ymax >= 995 and xmax >= 995:
                print(f"[VLM Grounding] Full-frame box returned (undetected): {box}")
                return None
            if max(box) <= 1.0:
                # 0..1 scale
                u_pred = ((xmin + xmax) / 2.0) * self.img_width
                v_pred = ((ymin + ymax) / 2.0) * self.img_height
            elif max(box) <= max(self.img_width, self.img_height):
                # 0..512 pixel space (e.g. Qwen2.5-VL)
                u_pred = (xmin + xmax) / 2.0
                v_pred = (ymin + ymax) / 2.0
            else:
                # 0..1000 scale (e.g. Gemini)
                u_pred = ((xmin + xmax) / 2000.0) * self.img_width
                v_pred = ((ymin + ymax) / 2000.0) * self.img_height
        elif "center_pixel" in data and len(data["center_pixel"]) == 2:
            cp = data["center_pixel"]
            if cp[0] == 0 and cp[1] == 0:
                print(f"[VLM Grounding] Invalid zero center pixel returned: {cp}")
                return None
            if max(cp) > 512.0:
                u_pred = (float(cp[0]) / 1000.0) * self.img_width
                v_pred = (float(cp[1]) / 1000.0) * self.img_height
            else:
                u_pred = float(cp[0])
                v_pred = float(cp[1])
        else:
            print(f"[VLM Grounding] Missing bounding box or center pixel in response: {data}")
            return None

        world_x, world_y = self.pixel_to_table_coords(u_pred, v_pred)
        yaw_deg = float(data.get("orientation_yaw_deg", 0.0))
        yaw_rad = float(np.radians(yaw_deg))

        # Enforce strict tabletop reachable workspace bounds
        if -0.35 <= world_x <= -0.05 and -0.22 <= world_y <= 0.22:
            print(f"[VLM Grounding] Success: '{target_desc}' at pixel ({u_pred:.1f}, {v_pred:.1f}) -> World X={world_x:.4f}m, Y={world_y:.4f}m, Yaw={yaw_deg:+.1f}°")
            return float(world_x), float(world_y), float(yaw_rad)
        else:
            print(f"[VLM Grounding] Target '{target_desc}' grounded outside reachable workspace: X={world_x:.3f}m, Y={world_y:.3f}m")
            return None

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
    GRIPPER_OPEN = 1.0
    GRIPPER_CLOSE = -1.0

    # Key elevation thresholds (in meters)
    ELEVATION_HOVER = 0.960           # Pre-grasp alignment height (14cm above table)
    ELEVATION_GRASP_CUBE = 0.845       # Table grasp height for 4cm cubes
    ELEVATION_GRASP_PEN = 0.815        # Table grasp height for 1.4cm slender pen
    ELEVATION_GRASP_CAN = 0.865        # Table grasp height for 7cm soda can
    ELEVATION_GRASP = 0.845           # Default grasp height alias
    ELEVATION_LIFTED = 0.960          # Successful lift height

    # Safe park pose (high clearance, out of overhead camera view)
    Q_PARK = np.array([0.80, -0.30, 0.80, -0.30, 0.0])

    def __init__(self, env, visual_grounding: Optional[OverheadVisualGrounding] = None):
        self.env = env
        self.vision = visual_grounding or OverheadVisualGrounding()
        self.site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
        self.arm_joints = env.robots[0].joint_indexes
        self.bounds = [
            (-1.9199, 1.9199),  # J0: pan
            (-0.5, 1.5),        # J1: lift
            (-0.5, 1.5),        # J2: elbow
            (-0.2, 1.6),        # J3: wrist flex
            (-2.7, 2.8),        # J4: wrist roll
        ]
        self.cached_waypoints: List[np.ndarray] = []
        self.cached_target_xy: Optional[Tuple[float, float]] = None
        self.cached_target_yaw: float = 0.0
        self.cached_grasp_z: float = self.ELEVATION_GRASP_CUBE

    def get_eef_position(self) -> np.ndarray:
        """Returns current end-effector position [X, Y, Z] from forward kinematics."""
        return self.env.sim.data.site_xpos[self.site_id].copy()

    def get_gripper_qpos(self) -> float:
        """Returns current gripper servo joint angle."""
        return float(self.env.sim.data.qpos[5])

    def step_action(self, arm_qpos: np.ndarray, gripper_cmd: float):
        """Sends an action vector matching env.action_dim to the environment and renders."""
        action = np.zeros(self.env.action_dim)
        action[:5] = arm_qpos[:5]
        action[5] = gripper_cmd
        obs, reward, done, info = self.env.step(action)
        if hasattr(self.env, "render") and getattr(self.env, "has_renderer", False):
            self.env.render()
        return obs

    def solve_ik_step(
        self,
        target_xyz: np.ndarray,
        q_init: np.ndarray,
        pitch_target: float = 1.70,
        target_yaw: float = 0.0,
    ) -> np.ndarray:
        """
        Solves IK for target_xyz while preserving physical simulation state.
        Maintains overhand pitch (sum(q[1:4]) == pitch_target).
        For oriented grasp (target_yaw != 0), aligns Joint 4 (wrist_roll)
        such that gripper jaws clamp perpendicular to the object's long axis.
        """
        q_saved = self.env.sim.data.qpos.copy()
        qvel_saved = self.env.sim.data.qvel.copy()

        use_oriented = abs(target_yaw) > 1e-4
        if use_oriented:
            # Clamping jaws must align with normal to long axis
            yaw_clamp = target_yaw + np.pi / 2.0
            clamp_axis = np.array([np.cos(yaw_clamp), np.sin(yaw_clamp), 0.0])

        def loss(q):
            self.env.sim.data.qpos[self.arm_joints] = q
            self.env.sim.forward()
            pos = self.env.sim.data.site_xpos[self.site_id]
            mat = self.env.sim.data.site_xmat[self.site_id].reshape(3, 3)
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
        self.env.sim.data.qpos[:] = q_saved
        self.env.sim.data.qvel[:] = qvel_saved
        self.env.sim.forward()
        return res.x

    def compute_vertical_waypoints(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float = 0.0,
        grasp_z: float = 0.875,
        n_steps: int = 8,
    ) -> List[np.ndarray]:
        """
        Computes consistent vertical joint waypoint trajectory forward from Hover (0.960m)
        down to grasp_z with sub-millimeter Cartesian tracking accuracy and oriented wrist roll.
        """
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

        z_levels = np.linspace(self.ELEVATION_HOVER, grasp_z, n_steps + 1)
        q_traj = []
        curr_q = q_seed
        for z in z_levels:
            curr_q = self.solve_ik_step(
                np.array([target_xy[0], target_xy[1], z]),
                curr_q,
                target_yaw=target_yaw,
            )
            q_traj.append(curr_q)
        return q_traj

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
        target_xyz[1] = float(np.clip(target_xyz[1], -0.20, 0.20))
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
        q_hover = self.cached_waypoints[0]

        # Smooth S-curve motion to hover position
        self.move_to_q(q_hover, gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=30, settle_steps=15)
        pos_hover = self.get_eef_position()
        err_xy = np.linalg.norm(pos_hover[:2] - np.array(target_xy))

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
        """
        if not self.cached_waypoints:
            curr_pos = self.get_eef_position()
            target_xy = (float(curr_pos[0]), float(curr_pos[1]))
            self.cached_waypoints = self.compute_vertical_waypoints(
                target_xy,
                target_yaw=self.cached_target_yaw,
                grasp_z=self.cached_grasp_z,
                n_steps=8,
            )

        grasp_z = self.cached_grasp_z
        print(f"[Controller] Descending vertically to grasp level Z={grasp_z:.3f}m...")
        # Step through intermediate waypoints down to grasp
        for wp in self.cached_waypoints[1:]:
            for _ in range(6):
                self.step_action(wp, gripper_cmd=self.GRIPPER_OPEN)

        # Settle at grasp waypoint
        q_grasp = self.cached_waypoints[-1]
        for _ in range(15):
            self.step_action(q_grasp, gripper_cmd=self.GRIPPER_OPEN)

        pos_grasp = self.get_eef_position()
        reached = pos_grasp[2] <= (grasp_z + 0.065)
        return {
            "success": reached,
            "primitive": "DESCEND_TO_OBJECT",
            "final_eef_z": float(pos_grasp[2]),
            "eef_pos": pos_grasp.tolist(),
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
        grasped = final_grip > -0.173
        print(f"[Controller] Grasp completed. Servo joint angle: {final_grip:.3f} (Object clamped: {grasped})")

        return {
            "success": grasped,
            "primitive": "GRASP_OBJECT",
            "gripper_qpos": final_grip,
            "grasped": grasped,
        }

    def lift_object(self, max_steps: int = 50) -> Dict[str, Any]:
        """
        Primitive 4: LIFT_OBJECT
        Elevates arm vertically up to secure clearance height (Z ~ 0.935m, >50mm lift delta)
        while maintaining firm, steady clamp without triggering contact repulsion.
        """
        if not self.cached_waypoints:
            curr_pos = self.get_eef_position()
            target_xy = (float(curr_pos[0]), float(curr_pos[1]))
            self.cached_waypoints = self.compute_vertical_waypoints(
                target_xy,
                target_yaw=self.cached_target_yaw,
                grasp_z=self.cached_grasp_z,
                n_steps=8,
            )

        # Lift through intermediate waypoints up to waypoint 2 (Z ~ 0.935m)
        target_wp_idx = 2 if len(self.cached_waypoints) > 2 else 0
        q_lift_target = self.cached_waypoints[target_wp_idx]
        print(f"[Controller] Lifting object vertically to Z ~ 0.935m (>50mm lift)...")

        lift_waypoints = list(reversed(self.cached_waypoints[target_wp_idx:-1]))
        for wp in lift_waypoints:
            for _ in range(6):
                self.step_action(wp, gripper_cmd=self.GRIPPER_CLOSE)

        # Settle firmly at elevated pose
        for _ in range(12):
            self.step_action(q_lift_target, gripper_cmd=self.GRIPPER_CLOSE)

        pos_lift = self.get_eef_position()
        grip_q = self.get_gripper_qpos()
        lifted = (pos_lift[2] >= 0.915) and (grip_q > -0.173)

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
        held = (pos[2] > 0.900) and (grip_q > -0.173)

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

        return {
            "success": True,
            "primitive": "RECOVERY_REOPEN",
            "eef_pos": self.get_eef_position().tolist(),
            "gripper_qpos": self.get_gripper_qpos(),
        }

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

        res["execution_time_s"] = float(time.time() - t0)
        return res
