"""
Sweep grasp elevations on red cube.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath("robosuite"))
sys.path.insert(0, os.path.abspath("src"))

from test_multi_object_env import MultiObjectLift
from robosuite.controllers import load_part_controller_config
from controllers.primitive_controller import SO101PrimitiveController

def test_cube_elevations():
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp_limits"] = [0, 2000]
    joint_config["kp"] = 600
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    env = MultiObjectLift(
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=["birdview"],
        camera_heights=512,
        camera_widths=512,
        use_camera_obs=False,
        controller_configs=controller_configs,
    )
    env.reset()
    controller = SO101PrimitiveController(env)

    for gz in [0.860, 0.845, 0.835, 0.825, 0.815]:
        controller.ELEVATION_GRASP_CUBE = gz
        cid = env.sim.model.body_name2id("red_cube_main")
        init_z = env.sim.data.body_xpos[cid][2]
        app = controller.execute_primitive("APPROACH_PRE_GRASP", target_color="red")
        desc = controller.execute_primitive("DESCEND_TO_OBJECT")
        grasp = controller.execute_primitive("GRASP_OBJECT")
        lift = controller.execute_primitive("LIFT_OBJECT")
        lifted_z = env.sim.data.body_xpos[cid][2]
        delta = (lifted_z - init_z) * 1000
        print(
            f"gz={gz:.3f} | Descend EEF Z={desc['final_eef_z']:.3f} | "
            f"Grasp={grasp['gripper_qpos']:.3f} | Lift={lift['gripper_qpos']:.3f} | "
            f"Delta={delta:+.1f} mm"
        )
        controller.execute_primitive("RECOVERY_REOPEN")
    env.close()

if __name__ == "__main__":
    test_cube_elevations()
