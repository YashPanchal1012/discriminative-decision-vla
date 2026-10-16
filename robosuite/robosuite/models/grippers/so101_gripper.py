"""
Gripper for the SO-101 (SO-ARM100) robot arm.
Features a 1-DOF moving jaw actuated by a Feetech STS3215 servo and an integrated wrist camera mount.
"""
import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class SO101Gripper(GripperModel):
    """
    1-DOF parallel/jaw gripper for the SO-101 open-source robotic arm.

    Args:
        idn (int or str): Number or unique identification string for this gripper instance
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/so101_gripper.xml"), idn=idn)

    def format_action(self, action):
        """
        Maps continuous action into physical jaw control.
        -1 => open, 1 => closed

        Args:
            action (np.array): gripper-specific action (dimension 1)

        Returns:
            np.array: Formatted action
        """
        assert len(action) == self.dof
        # STS3215 servo: moving jaw range is [-0.17453, 1.74533] rad (~0 to 100 deg)
        # Action: -1 maps to open (0.0 rad), 1 maps to closed (1.57 rad)
        self.current_action = np.clip(
            self.current_action + np.array([1.0]) * self.speed * np.sign(action), -1.0, 1.0
        )
        return self.current_action

    @property
    def init_qpos(self):
        # Open position by default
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
