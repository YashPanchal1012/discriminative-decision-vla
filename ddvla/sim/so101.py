"""
SO-101 arm and gripper, registered with robosuite so `robots="SO101"` works with the stock robosuite package.

The SO-101 is the open-source 5-DOF arm from TheRobotStudio and Hugging Face LeRobot, driven by Feetech
STS3215 servos. Its MJCF files and meshes live in ddvla/sim/assets/so101/; the upstream URDF and raw MJCF
they were built from are kept in assets/so101/reference/ for the real arm.

Importing this module is enough to register both models (ddvla.sim imports it).
"""
import os

import numpy as np
from robosuite.models.grippers import register_gripper
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.robots import register_robot_class

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "so101")


@register_gripper
class SO101Gripper(GripperModel):
    """1-DOF swing-jaw gripper driven by an STS3215 servo, with the wrist camera mount."""

    def __init__(self, idn=0):
        super().__init__(os.path.join(ASSET_DIR, "gripper.xml"), idn=idn)

    def format_action(self, action):
        """
        Integrates the command into a jaw target in [-1, 1]: +1 opens, -1 closes, 0 holds.
        Each step moves the target by `speed`; robosuite maps -1..1 onto the jaw range -0.17..1.75 rad.
        """
        assert len(action) == self.dof
        self.current_action = np.clip(
            self.current_action + np.array([1.0]) * self.speed * np.sign(action), -1.0, 1.0
        )
        return self.current_action

    @property
    def init_qpos(self):
        return np.array([0.0])

    @property
    def speed(self):
        return 0.2

    @property
    def dof(self):
        return 1

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["wrist_roll_follower_so101_v1"],
            "right_finger": ["moving_jaw_so101_v1"],
            "left_fingerpad": ["wrist_roll_follower_so101_v1"],
            "right_fingerpad": ["moving_jaw_so101_v1"],
        }


@register_robot_class("FixedBaseRobot")
class SO101(ManipulatorModel):
    """5-DOF SO-101 arm. Joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll."""

    arms = ["right"]

    def __init__(self, idn=0):
        super().__init__(os.path.join(ASSET_DIR, "robot.xml"), idn=idn)
        # Damping and friction of the STS3215 servos
        self.set_joint_attribute(attrib="damping", values=np.array((0.6, 0.6, 0.6, 0.6, 0.6)))
        self.set_joint_attribute(attrib="frictionloss", values=np.array((0.052, 0.052, 0.052, 0.052, 0.052)))

    @property
    def default_base(self):
        return "RethinkMinimalMount"

    @property
    def default_gripper(self):
        return {"right": "SO101Gripper"}

    @property
    def default_controller_config(self):
        # Not used: make_env() always passes its own joint-position controller config
        return {"right": "default_so101"}

    @property
    def init_qpos(self):
        # Ready pose, upright and pitched slightly toward the table
        return np.array([0.0, -0.4, 0.8, -0.4, 0.0])

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.4, -0.1, 0),
            "empty": (-0.4, 0, 0),
            "table": lambda table_length: (-0.12 - table_length / 2, 0, 0),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 0.6))

    @property
    def _horizontal_radius(self):
        return 0.35

    @property
    def arm_type(self):
        return "single"
