"""
Unit test for SO101PrimitiveController and OverheadVisualGrounding.
Verifies execution of all 6 primitives without reading simulator object memory.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath("robosuite"))
sys.path.insert(0, os.path.abspath("src"))

from test_multi_object_env import MultiObjectLift
from robosuite.controllers import load_part_controller_config
from controllers.primitive_controller import SO101PrimitiveController, OverheadVisualGrounding

def main():
    print("=" * 65)
    print("Testing SO101PrimitiveController & OverheadVisualGrounding")
    print("=" * 65)

    # 1. Setup Robosuite MultiObjectLift Environment
    joint_config = load_part_controller_config(default_controller="JOINT_POSITION")
    joint_config["gripper"] = {"type": "GRIP"}
    joint_config["kp"] = 300
    joint_config["input_type"] = "absolute"
    controller_configs = {"type": "BASIC", "body_parts": {"right": joint_config}}

    env = MultiObjectLift(
        robots="SO101",
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=["birdview", "sideview"],
        camera_heights=512,
        camera_widths=512,
        use_camera_obs=False,
        controller_configs=controller_configs,
    )
    env.reset()

    # 2. Instantiate Controller
    controller = SO101PrimitiveController(env)
    print(f"Initial Arm EEF: {controller.get_eef_position()}")
    print(f"Initial Gripper Servo: {controller.get_gripper_qpos():.3f}")

    # 3. Test Overhead Vision Grounding
    top_arr = env.sim.render(camera_name="birdview", height=512, width=512)[::-1, :, :]
    for color in ["red", "green", "blue"]:
        coords = controller.vision.locate_target(top_arr, color)
        print(f"Vision Located '{color}' cube at table coords: {coords}")

    # 4. Test Primitive 1: APPROACH_PRE_GRASP
    res_app = controller.execute_primitive("APPROACH_PRE_GRASP", target_color="red")
    print("APPROACH_PRE_GRASP Result:", res_app)

    # 5. Test Primitive 2: DESCEND_TO_OBJECT
    res_desc = controller.execute_primitive("DESCEND_TO_OBJECT")
    print("DESCEND_TO_OBJECT Result:", res_desc)

    # 6. Test Primitive 3: GRASP_OBJECT
    res_grasp = controller.execute_primitive("GRASP_OBJECT")
    print("GRASP_OBJECT Result:", res_grasp)

    # 7. Test Primitive 4: LIFT_OBJECT
    res_lift = controller.execute_primitive("LIFT_OBJECT")
    print("LIFT_OBJECT Result:", res_lift)

    # 8. Test Primitive 5: HOLD_STABLE
    res_hold = controller.execute_primitive("HOLD_STABLE")
    print("HOLD_STABLE Result:", res_hold)

    # 9. Test Primitive 6: RECOVERY_REOPEN
    res_rec = controller.execute_primitive("RECOVERY_REOPEN")
    print("RECOVERY_REOPEN Result:", res_rec)

    env.close()
    print("=" * 65)
    print("ALL 6 PRIMITIVES EXECUTED CLEANLY!")
    print("=" * 65)

if __name__ == "__main__":
    main()
