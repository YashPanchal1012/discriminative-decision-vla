"""
src/config.py

Centralized configuration, physical tolerances, and tuning parameters
for the SO-101 (SO-ARM100) 6-DOF robotic arm VLA system.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SO101Config:
    # --------------------------------------------------------------------------
    # Cartesian Elevation Thresholds (meters)
    # --------------------------------------------------------------------------
    ELEVATION_HOVER: float = 0.960           # Pre-grasp alignment height (14cm above table)
    ELEVATION_GRASP_CUBE: float = 0.874      # Cube grasp height (held-out sweep with pre-shape + 4 mm offset; 0.887 clamps only the top edge)
    ELEVATION_GRASP_PEN: float = 0.874       # Pen grasp height (held-out: 0.874 -> 7/8, 0.878 -> 6/8; <0.874 drives the fixed jaw into the table)
    ELEVATION_GRASP_CAN: float = 0.885       # Table grasp height for 7cm soda can
    ELEVATION_GRASP_DEFAULT: float = 0.874   # Default grasp height alias
    ELEVATION_LIFT_MIN: float = 0.915        # Minimum elevation to confirm lift
    ELEVATION_LIFTED: float = 0.960          # Full lift clearance height
    ELEVATION_CARRY: float = 0.990           # Transport height while carrying (held object clears the 7cm can)

    # --------------------------------------------------------------------------
    # Placement (PLACE skill)
    # --------------------------------------------------------------------------
    PLACE_GAP_M: float = 0.025               # Edge-to-edge gap between placed object and reference object
    PLACE_TOLERANCE_M: float = 0.030         # Max planar error of the placed object from the placement point
    PLACE_RELEASE_CLEARANCE_M: float = 0.005 # Release this far above the grasp height to avoid pressing into the table
    PLACE_X_BOUNDS: Tuple[float, float] = (-0.32, -0.17)  # Reliable reach region for placement (robot base at X=-0.52)
    PLACE_Y_BOUNDS: Tuple[float, float] = (-0.18, 0.18)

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
    GRIPPER_CLAMP_MAX: float = 0.800         # Below this and above min, object is in jaws
    GRIPPER_OPEN_THRESHOLD: float = 0.800    # Above this, gripper is considered wide open
    GRIPPER_HOLD_LOAD_MIN: float = 1.0       # |servo load| (N*m) above this with jaws not open = holding an object
                                             # (measured: pen 2.2, cube/can 3.35, empty-closed 0.02, open 0.04)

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
    WORKSPACE_X_BOUNDS: Tuple[float, float] = (-0.35, -0.05)
    WORKSPACE_Y_BOUNDS: Tuple[float, float] = (-0.22, 0.22)
    CONTOUR_AREA_MIN: float = 15.0
    CONTOUR_AREA_MAX: float = 500.0


# Default global instance
CONFIG = SO101Config()
