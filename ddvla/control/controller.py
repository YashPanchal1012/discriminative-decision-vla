"""
Arm motion for the SO-101: inverse kinematics, smooth joint trajectories, and the skill steps a plan is
made of (APPROACH, DESCEND, GRASP, LIFT, TRANSPORT, LOWER, RELEASE, plus RECOVER and DONE).

Only robot sensors are used, as on the real arm: joint encoders with forward kinematics for the gripper
position, the gripper servo angle and load, and the overhead camera through an ObjectLocator. Simulator
object positions are never read here (log.md Challenge 5).
"""
import time
from typing import Optional, Tuple, Dict, Any, List

import mujoco
import numpy as np
from scipy.optimize import minimize

from ..config import CONFIG
from ..perception.grounding import ObjectLocator
from ..sim.scene import render


class SO101Controller:
    """Runs plan steps on the SO-101 with absolute joint-position trajectories and IK."""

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

    def __init__(self, env, locator: Optional[ObjectLocator] = None):
        self.env = env
        self.locator = locator or ObjectLocator()
        self.site_id = env.sim.model.site_name2id("gripper0_right_grip_site")
        self.arm_joints = env.robots[0].joint_indexes

        # Gripper joint index in qpos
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
        # Grip-site height measured when the jaws last closed on an object, while it still rests on its surface.
        # The swing jaw pushes the object down as it closes and the arm yields, so this sits several mm above the
        # commanded grasp height. Releasing relative to it sets the object down instead of pushing it into the
        # table (log.md Challenge 60). None while nothing is held.
        self.grip_z: Optional[float] = None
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
        self.last_arm_cmd = np.array(arm_qpos[:5], dtype=float)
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
        stay_near: float = 0.0,
    ) -> np.ndarray:
        """
        Solves IK for target_xyz without mutating the live simulation state.
        Evaluates forward kinematics on an isolated MjData copy.
        Maintains true vertical overhand pitch (sum(q[1:4]) == pi/2 = 1.5708 rad).
        For oriented grasp (target_yaw != 0), aligns Joint 4 (wrist_roll)
        such that gripper jaws clamp perpendicular to the object's long axis.
        stay_near > 0 adds a cost on the change from q_init, so a chain of small moves keeps one arm
        configuration instead of jumping to the other elbow solution (direction mode, log.md Challenge 59).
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

            cost = 20000.0 * pos_err + 10.0 * pitch_err + 50.0 * yaw_err
            if stay_near:
                cost += stay_near * float(np.sum((q - q_init) ** 2))
            return cost

        res = minimize(
            loss,
            x0=q_init,
            bounds=self.bounds,
            method="L-BFGS-B",
            options={"maxiter": 60, "ftol": 1e-6},
        )
        return res.x

    def ik_seed(self, target_xy: Tuple[float, float], target_yaw: float = 0.0) -> np.ndarray:
        """Starting pose for IK toward target_xy: pan toward it, overhand pitch, wrist roll for the yaw."""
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

        return np.array([pan_est, 0.4, 0.6, 1.0, roll_est])

    def grip_point(
        self,
        target_xy: Tuple[float, float],
        target_yaw: float = 0.0,
        z_top: Optional[float] = None,
        jaw_offset: Optional[float] = None,
        q_seed: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Where grip_site must go for an object (or a placement spot) at target_xy. The SO-101 jaws are
        asymmetric: the fixed jaw's inner face sits only ~24 mm from grip_site while the open moving jaw swings
        fully clear. Shift the site away from the fixed jaw, along the jaw axis of the solved wrist orientation,
        so the object sits centered in the usable gap (log.md Challenge 45).
        """
        if z_top is None:
            z_top = self.ELEVATION_HOVER
        if q_seed is None:
            q_seed = self.ik_seed(target_xy, target_yaw)
        site_xy = np.array(target_xy, dtype=float)
        offset = float(self.grasp_jaw_offset_m if jaw_offset is None else jaw_offset)
        if abs(offset) > 1e-6:
            q_probe = self.solve_ik_step(np.array([site_xy[0], site_xy[1], z_top]), q_seed, target_yaw=target_yaw)
            jaw_x = self.jaw_axis_xy(q_probe)
            site_xy = site_xy - offset * jaw_x
        return site_xy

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
        q_seed = self.ik_seed(target_xy, target_yaw)
        site_xy = self.grip_point(target_xy, target_yaw, z_top, jaw_offset, q_seed=q_seed)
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
        self.locator.clear_cache()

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
    # PICK steps
    # --------------------------------------------------------------------------

    def approach_pre_grasp(
        self,
        target_xy: Optional[Tuple[float, float]] = None,
        target_yaw: Optional[float] = None,
        target_color: str = "red",
    ) -> Dict[str, Any]:
        """
        APPROACH: parks to clear the overhead camera, locates the target (unless its pose is given), and
        moves to hover 14 cm above it with the jaws turned for the grasp.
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
                loc = self.locator.locate(render(self.env, "birdview"), target_color)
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

    def descend_to_object(self) -> Dict[str, Any]:
        """DESCEND: moves straight down along the cached waypoints so the open jaws surround the object."""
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

        jaw_cmd = self.preshape_jaws(self.cached_waypoints[0])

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

        reached = (abs(actual_pos[2] - grasp_z) <= CONFIG.DESCENT_TOLERANCE_M) and (terminal_xy_err <= CONFIG.ALIGN_TOLERANCE_M)
        return {
            "success": reached,
            "primitive": "DESCEND_TO_OBJECT",
            "final_eef_z": float(actual_pos[2]),
            "eef_pos": actual_pos.tolist(),
            "terminal_xy_err_mm": float(terminal_xy_err * 1000.0),
        }

    def preshape_jaws(self, q_hold: np.ndarray) -> float:
        """
        Pre-shape: the SO-101 moving jaw swings on a hinge. Fully open (1.745 rad) it sits high and sweeps down
        over the object's top edge when closing. Partially closing it at hover (each close command lowers the
        servo target by ~0.19 rad; 0 = hold) brings the jaw down beside the object, so the final close only
        travels a few degrees onto the side face (log.md Challenge 45).
        Returns the gripper command that holds the jaw where it is: 0, or OPEN when pre-shaping is off.
        """
        if self.grasp_preshape_steps <= 0:
            return self.GRIPPER_OPEN
        for _ in range(self.grasp_preshape_steps):
            self.step_action(q_hold, gripper_cmd=self.GRIPPER_CLOSE)
        for _ in range(10):
            self.step_action(q_hold, gripper_cmd=0.0)
        return 0.0

    def grasp_object(self, clamp_steps: int = 35) -> Dict[str, Any]:
        """GRASP: holds position at grasp height and closes the jaws on the object."""
        q_grasp = self.cached_waypoints[-1] if self.cached_waypoints else self.env.sim.data.qpos[self.arm_joints].copy()
        print("[Controller] Clamping gripper jaws...")

        for _ in range(clamp_steps):
            self.step_action(q_grasp, gripper_cmd=self.GRIPPER_CLOSE)

        final_grip = self.get_gripper_qpos()
        # Servo joint angle: clamped on 4cm cube is ~ 0.25 to 0.45; clamped on thin pen is ~ -0.167 to -0.171; empty closed is <= -0.174
        grasped = self.is_holding()
        self.grip_z = float(self.get_eef_position()[2]) if grasped else None
        print(f"[Controller] Grasp completed. Servo angle {final_grip:.3f}, load {self.get_gripper_load():+.2f} N*m (Object clamped: {grasped})")

        return {
            "success": grasped,
            "primitive": "GRASP_OBJECT",
            "gripper_qpos": final_grip,
            "gripper_load": self.get_gripper_load(),
            "grasped": grasped,
        }

    def lift_object(self) -> Dict[str, Any]:
        """LIFT: raises the clamped object straight up to hover height on a smooth S-curve."""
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
        """DONE for a pick task: holds the lifted object in place and checks it is still held."""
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

    def recovery_reopen(self) -> Dict[str, Any]:
        """RECOVER: opens the jaws, rises to hover height and forgets the target so it is located again."""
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
        release_z = self.release_z()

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
        release_z = self.release_z()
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

    def release_z(self) -> float:
        """Grip-site height for releasing a held object: where it was gripped, plus a small clearance."""
        base = self.grip_z if self.grip_z is not None else self.cached_grasp_z
        return base + CONFIG.PLACE_RELEASE_CLEARANCE_M

    def release_object(self, target_color: str) -> Dict[str, Any]:
        """
        RELEASE: opens the jaws, rises straight up, parks, then re-locates the placed object in the
        overhead view to verify it landed at the placement point (no simulator ground truth).
        """
        self.grip_z = None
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
        self.locator.clear_cache()
        loc = self.locator.locate(render(self.env, "birdview"), target_color, use_cache=False)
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
    # Direction mode: straight moves and jaw actions (decision/direction.py)
    # --------------------------------------------------------------------------

    def move_to_ready(self) -> Dict[str, Any]:
        """Direction mode's start pose: hover height over the middle of the workspace, jaws open."""
        target = np.array(CONFIG.DIRECTION_READY_XYZ, dtype=float)
        q = self.solve_ik_step(target, self.ik_seed(target[:2]), target_yaw=0.0)
        self.move_to_q(q, gripper_cmd=self.GRIPPER_OPEN, trajectory_steps=30, settle_steps=15)
        return {"success": True, "eef_pos": self.get_eef_position().tolist()}

    def move_straight(self, target_xyz, target_yaw: float = 0.0, step_m: float = 0.015,
                      steps_per_waypoint: int = CONFIG.DESCEND_INTERMEDIATE_STEPS,
                      settle_steps: int = CONFIG.DESCEND_FINAL_SETTLE_STEPS,
                      reseed_roll: bool = True) -> Dict[str, Any]:
        """
        Moves grip_site along a straight line to target_xyz, solving IK every step_m and easing the joint
        targets between waypoints, then settles and corrects the remaining planar error once, the same
        steady-state compensation DESCEND uses. Without it, moves down ended 4 to 7 mm off sideways and the
        open jaws caught the object. The jaws keep their last command (open, pre-shape hold, or closed).
        The target is first clamped to the reachable box.

        With reseed_roll, the first waypoint's IK starts from the wrist roll ik_seed() picks for the target,
        the branch step mode uses. Started from the previous pose, the roll drifted to its 2.8 rad joint limit,
        which left the jaws 8 degrees off the cube faces with the fixed jaw on the wrong side. Pass
        reseed_roll=False while holding an object: ik_seed's roll wraps at +-2 rad, and a wrap mid-carry spins
        the wrist half a turn and throws the object out. Every waypoint's IK also pays
        for joint change (stay_near), because near the edge of the reach the solver otherwise jumped to the
        other elbow configuration mid-move and threw a held cube out of the jaws.
        """
        start = self.get_eef_position()
        target = self._clamp_to_box(target_xyz)
        n = max(1, int(np.ceil(np.linalg.norm(target - start) / step_m)))
        q_prev = self.env.sim.data.qpos[self.arm_joints].copy()
        q = q_prev
        cmd = self.last_gripper_cmd
        for i in range(1, n + 1):
            seed = q_prev
            if i == 1 and reseed_roll:
                seed = q_prev.copy()
                seed[4] = self.ik_seed(target[:2], target_yaw)[4]
            q = self.solve_ik_step(start + (target - start) * (i / n), seed, target_yaw=target_yaw, stay_near=1.0)
            for s in range(1, steps_per_waypoint + 1):
                self.step_action(q_prev + (q - q_prev) * (s / steps_per_waypoint), cmd)
            q_prev = q
        for _ in range(settle_steps):
            self.step_action(q, cmd)
        return self._finish_move(start, target, target_yaw, cmd)

    def move_joint(self, target_xyz, target_yaw: float = 0.0, trajectory_steps: int = 30,
                   settle_steps: int = 15) -> Dict[str, Any]:
        """
        Joint-space move to the IK solution for target_xyz, the motion step mode's TRANSPORT uses: the target
        pose comes from ik_seed(), so the arm keeps step mode's configuration, and the joints move smoothly while
        the gripper path curves. Direction mode carries objects sideways this way, because straight lines near
        the edge of the reach swung the shoulder and elbow and shook held cubes loose. Of the two symmetric
        wrist-roll branches, the one nearer the current roll is used, so a held object never turns half around.
        """
        start = self.get_eef_position()
        target = self._clamp_to_box(target_xyz)
        cmd = self.last_gripper_cmd
        seed = self.ik_seed(target[:2], target_yaw)
        roll_now = float(self.env.sim.data.qpos[self.arm_joints][4])
        other = seed[4] + np.pi if seed[4] < 0 else seed[4] - np.pi
        lo, hi = self.bounds[4]
        if lo <= other <= hi and abs(other - roll_now) < abs(seed[4] - roll_now):
            seed[4] = other
        q = self.solve_ik_step(target, seed, target_yaw=target_yaw)
        self.move_to_q(q, gripper_cmd=cmd, trajectory_steps=trajectory_steps, settle_steps=settle_steps)
        return self._finish_move(start, target, target_yaw, cmd)

    def _clamp_to_box(self, target_xyz) -> np.ndarray:
        target = np.array(target_xyz, dtype=float)
        target[0] = float(np.clip(target[0], -0.45, -0.18))
        target[1] = float(np.clip(target[1], -0.27, 0.27))
        target[2] = float(np.clip(target[2], self.ELEVATION_GRASP_PEN, 1.05))
        return target

    def _finish_move(self, start: np.ndarray, target: np.ndarray, target_yaw: float, cmd: float) -> Dict[str, Any]:
        """Corrects the remaining planar error once (DESCEND's steady-state compensation) and reports the move."""
        end = self.get_eef_position()
        xy_err = target[:2] - end[:2]
        if float(np.linalg.norm(xy_err)) > CONFIG.DESCENT_CORRECTION_THRESHOLD_M:
            corrected = np.array([target[0] + xy_err[0], target[1] + xy_err[1], target[2]])
            q = self.solve_ik_step(corrected, self.env.sim.data.qpos[self.arm_joints], target_yaw=target_yaw)
            self.move_to_q(q, gripper_cmd=cmd, trajectory_steps=12, settle_steps=10)
            end = self.get_eef_position()
        return {
            "success": True,
            "target": target.tolist(),
            "eef_pos": end.tolist(),
            "moved_mm": float(np.linalg.norm(end - start) * 1000.0),
            "err_mm": float(np.linalg.norm(end - target) * 1000.0),
        }

    def jaw_offset_xy(self) -> np.ndarray:
        """
        The grip-site shift for the arm's current wrist orientation: grasp_jaw_offset_m away from the fixed jaw.
        grip_point() derives the same shift from a fresh IK seed, which is right for step mode's single IK chain.
        In direction mode the wrist arrives through many small moves and can rest on the other symmetric branch,
        180 degrees around, where that shift points the wrong way and lands the fixed jaw on the object.
        """
        q = self.env.sim.data.qpos[self.arm_joints].copy()
        return -float(self.grasp_jaw_offset_m) * self.jaw_axis_xy(q)

    def hold_target(self) -> np.ndarray:
        """The arm target to hold while the jaws move: the last command, not the sagged measured pose."""
        q = getattr(self, "last_arm_cmd", None)
        return q.copy() if q is not None else self.env.sim.data.qpos[self.arm_joints].copy()

    def close_jaws(self) -> Dict[str, Any]:
        """CLOSE: closes the jaws in place. Success means something is now held."""
        q = self.hold_target()
        for _ in range(CONFIG.CLAMP_STEPS_GRASP):
            self.step_action(q, self.GRIPPER_CLOSE)
        holding = self.is_holding()
        self.grip_z = float(self.get_eef_position()[2]) if holding else None
        return {"success": holding, "gripper_qpos": self.get_gripper_qpos(),
                "gripper_load": self.get_gripper_load()}

    def open_jaws(self) -> Dict[str, Any]:
        """OPEN: opens the jaws in place."""
        self.grip_z = None
        q = self.hold_target()
        for _ in range(CONFIG.CLAMP_STEPS_GRASP):
            self.step_action(q, self.GRIPPER_OPEN)
        return {"success": True, "gripper_qpos": self.get_gripper_qpos()}

    # --------------------------------------------------------------------------
    # Plan-Step Dispatcher (multi-task)
    # --------------------------------------------------------------------------

    def execute_step(self, step, object_poses: Dict[str, Tuple[float, float, float]], color_of) -> Dict[str, Any]:
        """
        Executes one plan step.
          step:         planning.plan.Step (kind, obj, place_xy, ...)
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
