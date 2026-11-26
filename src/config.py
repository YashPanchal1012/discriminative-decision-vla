"""
src/config.py

Centralized configuration, physical tolerances, and tuning parameters
for the SO-101 (SO-ARM100) 6-DOF robotic arm VLA system.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SO101Config:
    # --------------------------------------------------------------------------
    # Cartesian Elevation Thresholds (meters)
    # --------------------------------------------------------------------------
    ELEVATION_HOVER: float = 0.960           # Pre-grasp alignment height (14cm above table)
    ELEVATION_GRASP_CUBE: float = 0.874      # Cube grasp height (held-out sweep with pre-shape + 4 mm offset; 0.887 clamps only the top edge)
    ELEVATION_GRASP_PEN: float = 0.874       # Pen grasp height (held-out: 0.874 -> 7/8, 0.878 -> 6/8; <0.874 drives the fixed jaw into the table)
    ELEVATION_GRASP_CAN: float = 0.885       # Table grasp height for the 76 mm soda can
    ELEVATION_GRASP_DEFAULT: float = 0.874   # Default grasp height alias
    ELEVATION_LIFT_MIN: float = 0.915        # Minimum elevation to confirm lift
    ELEVATION_LIFTED: float = 0.960          # Full lift clearance height
    ELEVATION_CARRY: float = 0.990           # Transport height while carrying (held object clears the 76 mm can)

    # --------------------------------------------------------------------------
    # Placement (PLACE skill)
    # --------------------------------------------------------------------------
    PLACE_GAP_M: float = 0.025               # Edge-to-edge gap between placed object and reference object
    PLACE_TOLERANCE_M: float = 0.030         # Max planar error of the placed object from the placement point
    PLACE_RELEASE_CLEARANCE_M: float = 0.005 # Release this far above the grasp height to avoid pressing into the table

    # --------------------------------------------------------------------------
    # Reach Workspace: a polar sector around the robot base (log.md Challenge 47)
    # --------------------------------------------------------------------------
    # Position IK is accurate out to r ~ 0.36 m, but the overhand pitch (IK_PITCH_TARGET_RAD) only holds
    # within ~10 deg out to r ~ 0.30 m; beyond that the gripper tilts. Wide bearings are fine up to r ~ 0.26 m.
    ROBOT_BASE_XY: Tuple[float, float] = (-0.52, 0.0)
    REACH_RADIUS_M: Tuple[float, float] = (0.19, 0.31)     # Spawn + placement radius from the base
    REACH_BEARING_MAX_DEG: float = 55.0                    # |bearing| from the base's forward (+X) axis
    TABLE_NEAR_EDGE_X: float = -0.36                       # Table edge is X = -0.40 (base sits off-table); keep 4 cm in
    SPAWN_MIN_GAP_M: float = 0.05                          # Min edge-to-edge clearance between spawned objects
    # Robot stand (fixed_mount0_pedestal visual mesh): rises 66 mm above the table but has no collision geometry
    # there, so objects could spawn visibly inside it. Measured outline: radius 0.161 m, plus a tab straight
    # ahead (|bearing| <= 15 deg) out to 0.198 m.
    STAND_RADIUS_M: float = 0.165
    STAND_TAB_RADIUS_M: float = 0.200
    STAND_TAB_HALF_DEG: float = 15.0
    STAND_CLEARANCE_M: float = 0.025                       # Min gap between an object's edge and the stand
    PERCEPTION_RADIUS_M: Tuple[float, float] = (0.14, 0.38)  # Looser sector for accepting detections (r < 0.14 is the base)
    PERCEPTION_BEARING_MAX_DEG: float = 70.0
    PERCEPTION_MIN_X: float = -0.40                        # The real table edge; detections near X=-0.36 jitter past it

    # --------------------------------------------------------------------------
    # Physical Tolerances & Success Thresholds
    # --------------------------------------------------------------------------
    ALIGN_TOLERANCE_M: float = 0.025         # Max horizontal planar error for alignment (25mm)
    IK_PITCH_TARGET_RAD: float = 1.70        # sum(q1..q3): pi/2 = vertical; 1.70 = ~7.5 deg overhand cradle (log.md Ch. 25, 45)
    GRASP_PRESHAPE_CLOSE_STEPS: int = 5      # Close commands at hover before descent (5 -> jaw ~0.785 rad, 6 -> ~0.593 rad); 0 = off
    GRASP_JAW_OFFSET_M: float = 0.004        # Grip-site shift away from the fixed jaw along the jaw axis (asymmetric SO-101 jaws)
    DESCENT_TOLERANCE_M: float = 0.020       # Max vertical delta from grasp Z to declare descend success (20mm)
    DESCENT_CORRECTION_THRESHOLD_M: float = 0.004 # Max horizontal drift before mid-descent IK correction (4mm)
    HOVER_ELEVATION_TOLERANCE_M: float = 0.040 # Max vertical delta from hover elevation (40mm)

    # --------------------------------------------------------------------------
    # Gripper Aperture & Servo Joint Thresholds
    # --------------------------------------------------------------------------
    GRIPPER_OPEN_CMD: float = 1.0            # Normalized command to open gripper
    GRIPPER_CLOSE_CMD: float = -1.0          # Normalized command to close gripper
    GRIPPER_CLAMP_MIN: float = -0.173        # Above this, gripper has stalled against an object (clamped)
    GRIPPER_CLAMP_MAX: float = 0.650         # Below this and above min, object is in jaws
    GRIPPER_OPEN_THRESHOLD: float = 0.650    # At or above this, the jaws count as open (wide open or pre-shaped)
                                             # Measured (log.md Ch. 51): open 1.745, pre-shaped 0.785, clamped cube
                                             # 0.36-0.48, can -0.04, pen -0.173. Was 0.800, which put the pre-shaped
                                             # jaw on the closed side. Keep GRASP_PRESHAPE_CLOSE_STEPS <= 5 (6 -> 0.593).
    GRIPPER_HOLD_LOAD_MIN: float = 0.5       # |servo load| (N*m) above this with jaws not open = holding an object
                                             # (measured: hex pen 0.90-1.08, cube/can 3.35, empty-closed 0.015, open 0.04;
                                             #  was 1.0 when the pen was a 14 mm box reading 2.2; log.md Ch. 47)

    # --------------------------------------------------------------------------
    # Controller Motion Trajectory & Settle Steps
    # --------------------------------------------------------------------------
    KP_DEFAULT: int = 3000                   # Joint position controller proportional gain (3000 provides tight Cartesian tracking)
    KP_MIN: int = 0
    KP_MAX: int = 5000

    TRAJECTORY_STEPS_MOVE: int = 25          # Steps for cosine S-curve interpolation
    SETTLE_STEPS_MOVE: int = 15              # Settle steps after general move
    PARK_TRAJECTORY_STEPS: int = 20
    PARK_SETTLE_STEPS: int = 8

    DESCEND_INTERMEDIATE_STEPS: int = 12     # Steps per intermediate descent waypoint (was 6)
    DESCEND_FINAL_SETTLE_STEPS: int = 30     # Final settle steps at grasp waypoint (was 15)
    CLAMP_STEPS_GRASP: int = 35              # Steps to clamp gripper jaws firmly
    LIFT_INTERMEDIATE_STEPS: int = 8         # Steps per intermediate lift waypoint
    LIFT_FINAL_SETTLE_STEPS: int = 16        # Settle steps at elevated lift pose
    HOLD_STEPS: int = 15                     # Steps for holding elevated pose

    # --------------------------------------------------------------------------
    # System 1 / System 2 Decision Arbitration
    # --------------------------------------------------------------------------
    SYS1_CONFIDENCE_THRESHOLD: float = 0.45  # System 1 must meet/exceed this to override VLM intent

    # --------------------------------------------------------------------------
    # Visual Grounding & Workspace Envelope
    # --------------------------------------------------------------------------
    VLM_CONFIDENCE_MIN: float = 0.35
    CONTOUR_AREA_MIN: float = 15.0
    CONTOUR_AREA_MAX: float = 500.0


# Default global instance
CONFIG = SO101Config()


# ------------------------------------------------------------------------------
# Workspace geometry helpers (world frame, meters)
# ------------------------------------------------------------------------------

def base_polar(x: float, y: float) -> Tuple[float, float]:
    """(radius m, bearing rad) of a table point relative to the robot base; bearing 0 = straight ahead (+X)."""
    dx, dy = x - CONFIG.ROBOT_BASE_XY[0], y - CONFIG.ROBOT_BASE_XY[1]
    return float(np.hypot(dx, dy)), float(np.arctan2(dy, dx))


def in_sector(x: float, y: float, radius: Tuple[float, float], bearing_max_deg: float, min_x: float) -> bool:
    r, b = base_polar(x, y)
    return radius[0] <= r <= radius[1] and abs(b) <= np.radians(bearing_max_deg) and x >= min_x


def in_perception_workspace(x: float, y: float) -> bool:
    """True if a detection lies on the table within (a margin around) the arm's reach; rejects the base and arm."""
    return in_sector(x, y, CONFIG.PERCEPTION_RADIUS_M, CONFIG.PERCEPTION_BEARING_MAX_DEG, CONFIG.PERCEPTION_MIN_X)


def clamp_to_reach(x: float, y: float) -> Tuple[float, float]:
    """Nearest-ish point inside the reach sector (radius and bearing clipped, then the table edge)."""
    r, b = base_polar(x, y)
    r = float(np.clip(r, *CONFIG.REACH_RADIUS_M))
    bmax = np.radians(CONFIG.REACH_BEARING_MAX_DEG)
    b = float(np.clip(b, -bmax, bmax))
    cx = CONFIG.ROBOT_BASE_XY[0] + r * np.cos(b)
    cy = CONFIG.ROBOT_BASE_XY[1] + r * np.sin(b)
    return max(float(cx), CONFIG.TABLE_NEAR_EDGE_X), float(cy)
