"""
SO-101 robot arm model.
5-DOF arm actuated by Feetech STS3215 serial bus servos with 1-DOF gripper.
Designed by TheRobotStudio & Hugging Face LeRobot.
"""
import numpy as np

from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.utils.mjcf_utils import xml_path_completion


class SO101(ManipulatorModel):
    """
    SO-101 is an open-source, 3D-printable robotic arm with Feetech STS3215 servos.

    Args:
        idn (int or str): Number or some other unique identification string for this robot instance
    """

    arms = ["right"]

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("robots/so101/robot.xml"), idn=idn)

        # Set joint damping and friction matching physical STS3215 servo characteristics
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
        return {"right": "default_so101"}

    @property
    def init_qpos(self):
        # Ready pose: upright and slightly pitched forward towards table
        # [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]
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
